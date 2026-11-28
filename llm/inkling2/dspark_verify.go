//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// recordTap retains the residual stream entering a visit when the DSpark
// head taps it. No-op without an active tap state.
func (m *Model) recordTap(visit int, h tensor.Array) {
	t := m.tap
	if t == nil {
		return
	}
	_ = h.AsyncEval()
	if !t.want[visit] {
		return
	}
	t.byVisit[visit] = m.b.RetainArray(h)
}

// dsparkTapState collects the hidden states the DSpark head reads while a
// forward runs. Visit i is tapped by recording the residual stream entering
// it; the last tap (index == number of visits) is the final normalized
// hidden. Set on the Model for the duration of a speculative forward.
type dsparkTapState struct {
	visits   []int // sorted tap visit indices, excluding the final-norm tap
	want     map[int]bool
	byVisit  map[int]tensor.Array // [B, L, H] retained
	final    tensor.Array         // [B, L, H] final normalized hidden
	numVisit int
}

func newTapState(visits []int, numVisits int) *dsparkTapState {
	t := &dsparkTapState{visits: visits, want: map[int]bool{}, byVisit: map[int]tensor.Array{}, numVisit: numVisits}
	for _, v := range visits {
		if v < numVisits {
			t.want[v] = true
		}
	}
	return t
}

func (t *dsparkTapState) free() {
	for _, a := range t.byVisit {
		freeArr(a)
	}
	t.byVisit = nil
	freeArr(t.final)
}

// fused stacks the taps as [T, numTaps, H] in tap order. Callers own the
// result. The forward must have run with B == 1.
func (t *dsparkTapState) fused(b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	rows := make([]tensor.Array, 0, len(t.visits))
	for _, v := range t.visits {
		if v >= t.numVisit {
			continue // the final-norm tap
		}
		a := t.byVisit[v]
		if a == nil {
			return nil, fmt.Errorf("inkling2: dspark: tap %d not recorded", v)
		}
		rows = append(rows, a)
	}
	rows = append(rows, t.final)
	// Each row is [1, L, H]; Stack gives [numTaps, 1, L, H]. Move the tap
	// axis after the position axis and drop the batch: [L, numTaps, H].
	stacked, err := b.Stack(rows, s)
	if err != nil {
		return nil, err
	}
	defer stacked.Free()
	moved, err := b.TransposeAxes(stacked, []int{1, 2, 0, 3}, s)
	if err != nil {
		return nil, err
	}
	defer moved.Free()
	sh := moved.Shape()
	return b.Reshape(moved, []int{sh[1], sh[2], sh[3]}, s)
}

// specForward runs the target over ids ([1, L] int32) at startPos with the
// DSpark taps on and returns fp32 logits at every position ([L, V_unpadded],
// softcapped) and the fused taps ([L, numTaps, H]). The caller owns both.
func (m *Model) specForward(ids tensor.Array, seqLen, startPos int, cache *llm.KVCache) (tensor.Array, tensor.Array, error) {
	b, s := m.b, m.s
	cfg := m.cfg
	defer m.freePrefillTables()
	taps := newTapState(m.dsparkTaps(), m.CacheSlots())
	m.tap = taps
	defer func() {
		m.tap = nil
		taps.free()
	}()

	h, err := m.w.embedTokens.Lookup(ids, b, s)
	if err != nil {
		return nil, nil, fmt.Errorf("inkling2: spec: embed: %w", err)
	}
	defer h.Free()
	h, err = b.Reshape(h, []int{1, seqLen, cfg.HiddenSize}, s)
	if err != nil {
		return nil, nil, err
	}
	defer h.Free()
	h, err = m.o.rmsNorm(h, m.w.embedNorm, float32(cfg.RMSNormEPS))
	if err != nil {
		return nil, nil, err
	}
	defer h.Free()

	pos, err := m.positions(startPos, seqLen)
	if err != nil {
		return nil, nil, err
	}
	defer pos.Free()
	blocks, err := b.Zeros([]int{0, 1, seqLen, cfg.HiddenSize}, tensor.Float32, s)
	if err != nil {
		return nil, nil, err
	}
	defer blocks.Free()

	h, blocks, err = m.runDecoder(h, blocks, pos, seqLen, startPos, cache)
	if err != nil {
		return nil, nil, err
	}
	defer h.Free()
	defer blocks.Free()
	if err := m.trimLocalSlots(cache, seqLen > 1); err != nil {
		return nil, nil, err
	}

	// Final block attention, final norm (tap 48), head at every position.
	normedResidual, err := m.o.unweightedRMSNorm(h, float32(cfg.RMSNormEPS), nil)
	if err != nil {
		return nil, nil, err
	}
	defer normedResidual.Free()
	finalIn, err := m.blockAttention(m.w.finalInputQuery, blocks, normedResidual)
	if err != nil {
		return nil, nil, err
	}
	defer finalIn.Free()
	finalNormed, err := m.o.rmsNorm(finalIn, m.w.finalNorm, float32(cfg.RMSNormEPS))
	if err != nil {
		return nil, nil, err
	}
	defer finalNormed.Free()
	taps.final, err = b.AsType(finalNormed, m.dtype, s)
	if err != nil {
		return nil, nil, err
	}

	flat, err := b.Reshape(finalNormed, []int{seqLen, cfg.HiddenSize}, s)
	if err != nil {
		return nil, nil, err
	}
	defer flat.Free()
	logits, err := m.logitsW.Logits(flat, b, s) // [L, V]
	if err != nil {
		return nil, nil, err
	}
	defer logits.Free()
	capped, err := m.o.softcap(logits, float32(cfg.FinalLogitSoftcapping))
	if err != nil {
		return nil, nil, err
	}
	defer capped.Free()
	cappedF, err := b.AsType(capped, tensor.Float32, s)
	if err != nil {
		return nil, nil, err
	}
	defer cappedF.Free()
	if n := cfg.UnpaddedVocabSize; n > 0 && n < cappedF.Shape()[1] {
		cappedF, err = b.Slice(cappedF, []int{0, 0}, []int{seqLen, n}, []int{1, 1}, s)
		if err != nil {
			return nil, nil, err
		}
		defer cappedF.Free()
	}
	if err := cappedF.Eval(); err != nil {
		return nil, nil, err
	}
	out := b.RetainArray(cappedF)
	fused, err := taps.fused(b, s)
	if err != nil {
		out.Free()
		return nil, nil, err
	}
	if err := fused.Eval(); err != nil {
		out.Free()
		fused.Free()
		return nil, nil, err
	}
	if cache != nil {
		if err := cache.FlushPending(); err != nil {
			out.Free()
			fused.Free()
			return nil, nil, fmt.Errorf("inkling2: spec: flush kv cache: %w", err)
		}
	}
	return out, fused, nil
}

// dsparkSeedRows is how many prompt tokens seed the drafter context.
const dsparkSeedRows = 64

// seedDSparkContext re-runs the last dsparkSeedRows cached tokens through a
// tapped forward on a snapshot of cache, feeding the taps to the drafter.
// pos is the position of the next token (the cache length).
func (m *Model) seedDSparkContext(cache *llm.KVCache, pos int) error {
	if pos <= 0 {
		return fmt.Errorf("inkling2: dspark: cannot seed context at pos %d", pos)
	}
	n := pos
	if n > dsparkSeedRows {
		n = dsparkSeedRows
	}
	snap := cache.SnapshotPrefix()
	// The cache holds no token ids; the caller cannot hand them over through
	// the MTPArchitecture interface, so the seed reads them back from the
	// embedding of the cached positions is impossible — the caller passes
	// them via dspark.seedIDs (set by Generate's first round).
	ids := m.dsparkSeed
	if len(ids) < pos {
		snap.Free()
		return fmt.Errorf("inkling2: dspark: no seed ids (have %d, need %d)", len(ids), pos)
	}
	tail := ids[pos-n : pos]
	arr := make([]int32, n)
	for i, v := range tail {
		arr[i] = int32(v)
	}
	a, err := m.b.NewArrayFromInt32(arr, []int{1, n})
	if err != nil {
		snap.Free()
		return err
	}
	seedLogits, fused, err := m.specForward(a, n, pos-n, cache)
	a.Free()
	if seedLogits != nil {
		defer seedLogits.Free()
	}
	if rerr := cache.RestorePrefix(snap); rerr != nil && err == nil {
		err = rerr
	}
	snap.Free()
	if err != nil {
		return err
	}
	defer fused.Free()
	return m.dspark.updateContext(fused)
}

// SetSpecPrompt records the prompt ids the cache holds, for seeding the
// drafter context on the first speculative round.
func (m *Model) SetSpecPrompt(ids []int) {
	if m.dspark == nil {
		return
	}
	m.dspark.resetContext()
	m.dsparkSeed = append(m.dsparkSeed[:0], ids...)
}

// dsparkTaps lists the head's target_layer_ids, or nil without a head.
func (m *Model) dsparkTaps() []int {
	if m.dspark == nil {
		return nil
	}
	return m.dspark.cfg.TargetLayerIDs
}

// MTPAvailable reports whether the checkpoint bundles the DSpark drafter.
func (m *Model) MTPAvailable() bool { return m.dspark != nil }

// ForwardDecodeMTP runs one DSpark round at position pos: draft k tokens,
// verify them with one target forward, keep the longest accepted prefix and
// the target's own next token. After the call the cache holds positions
// 0..pos+len(out)-1 and the drafter context covers the same rows.
func (m *Model) ForwardDecodeMTP(nextToken int, pos int, cache *llm.KVCache, k int) ([]int, error) {
	d := m.dspark
	if d == nil {
		return nil, fmt.Errorf("inkling2: dspark: no drafter loaded")
	}
	if k > d.maxDraft() {
		k = d.maxDraft()
	}
	if k <= 0 || cache == nil {
		return nil, fmt.Errorf("inkling2: dspark: invalid round (k=%d)", k)
	}
	embed := func(ids tensor.Array) (tensor.Array, error) {
		e, err := m.w.embedTokens.Lookup(ids, m.b, m.s)
		if err != nil {
			return nil, err
		}
		defer e.Free()
		r, err := m.b.Reshape(e, []int{1, m.cfg.HiddenSize}, m.s)
		if err != nil {
			return nil, err
		}
		defer r.Free()
		return m.o.rmsNorm(r, m.w.embedNorm, float32(m.cfg.RMSNormEPS))
	}
	baseProject := func(x tensor.Array) (tensor.Array, error) {
		return m.logitsW.Logits(x, m.b, m.s)
	}

	// The first round has no drafter context: seed it from the prompt's
	// tail with a tapped forward on a snapshot, so the head has rows to
	// attend to. The prompt prefill itself runs untapped.
	if d.ctxLen == 0 {
		if err := m.seedDSparkContext(cache, pos); err != nil {
			return nil, err
		}
	}

	snap := cache.SnapshotPrefix()
	committed := func() { snap.Free() }
	rollback := func() error {
		if err := cache.RestorePrefix(snap); err != nil {
			return fmt.Errorf("inkling2: dspark: rollback: %w", err)
		}
		return nil
	}

	draft, err := d.draft(nextToken, pos, k, embed, baseProject, m.cfg.UnpaddedVocabSize)
	if err != nil {
		rollback()
		committed()
		return nil, fmt.Errorf("draft stage: %w", err)
	}
	if len(draft) == 0 {
		rollback()
		committed()
		return nil, fmt.Errorf("inkling2: dspark: empty draft")
	}
	if err := rollback(); err != nil {
		committed()
		return nil, err
	}

	// Verify [anchor, draft...] in one forward.
	width := 1 + len(draft)
	verify := make([]int32, width)
	verify[0] = int32(nextToken)
	for i, t := range draft {
		verify[i+1] = int32(t)
	}
	ids, err := m.b.NewArrayFromInt32(verify, []int{1, width})
	if err != nil {
		committed()
		return nil, err
	}
	logits, fused, err := m.specForward(ids, width, pos, cache)
	ids.Free()
	if err != nil {
		rollback()
		committed()
		return nil, fmt.Errorf("verify stage: %w", err)
	}
	defer logits.Free()
	defer fused.Free()

	lf, err := logits.Float32Data()
	if err != nil {
		rollback()
		committed()
		return nil, err
	}
	v := logits.Shape()[1]
	truth := make([]int, width)
	for i := 0; i < width; i++ {
		row := lf[i*v : (i+1)*v]
		best := 0
		for j := 1; j < len(row); j++ {
			if row[j] > row[best] {
				best = j
			}
		}
		truth[i] = best
	}
	// Accept the longest prefix whose target argmax equals the draft.
	n := 0
	for n < len(draft) && draft[n] == truth[n] {
		n++
	}
	out := append(append([]int{}, draft[:n]...), truth[n])

	// Keep anchor + accepted rows; drop the rest from the target cache.
	keep := n + 1
	if keep < width {
		if err := rollback(); err != nil {
			committed()
			return nil, err
		}
		rerun := verify[:keep]
		rerunArr, err := m.b.NewArrayFromInt32(rerun, []int{1, keep})
		if err != nil {
			committed()
			return nil, err
		}
		// Re-run the kept prefix; logits are the same as the verify's first
		// keep rows, so discard them.
		rLogits, rFused, err := m.specForward(rerunArr, keep, pos, cache)
		rerunArr.Free()
		if rLogits != nil {
			rLogits.Free()
			rFused.Free()
		}
		if err != nil {
			committed()
			return nil, fmt.Errorf("rerun stage: %w", err)
		}
	}
	committed()

	// Drafter context: anchor + accepted rows ([0..n]).
	keptFused, err := m.b.Slice(fused, []int{0, 0, 0}, []int{keep, fused.Shape()[1], fused.Shape()[2]}, []int{1, 1, 1}, m.s)
	if err != nil {
		return nil, err
	}
	defer keptFused.Free()
	err = d.updateContext(keptFused)
	if err != nil {
		return nil, fmt.Errorf("ctx stage: %w", err)
	}
	return out, nil
}
