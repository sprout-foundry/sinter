//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// compiledDecodeBody is the closure body: one full decode step over all
// layer visits, with the cache state threaded through as explicit inputs and
// outputs. MLX runs it once to capture the graph and then replays the
// compiled plan, so every shape here must be static for the generation.
//
// The block-snapshot stack is per position, so a decode step starts it empty
// and it never crosses the closure boundary. Its size at every layer visit is
// fixed by the config, which keeps the appends shape-static. The loop passes
// are unrolled, so each visit has its own slot.
func (m *Model) compiledDecodeBody(in []*mlx.Array) ([]*mlx.Array, error) {
	cfg := m.cfg
	slots := m.CacheSlots()
	if want := compiledLeadIO + slotIO*slots; len(in) != want {
		return nil, fmt.Errorf("inkling2: compiled body: got %d inputs, want %d", len(in), want)
	}

	st := &compiledState{
		pos:     tensor.Array(in[1]),
		ringPos: tensor.Array(in[2]),
		kBufs:   make([]tensor.Array, slots),
		vBufs:   make([]tensor.Array, slots),
		convs:   make([]convWindows, slots),
	}
	for slot := 0; slot < slots; slot++ {
		base := compiledLeadIO + slotIO*slot
		st.kBufs[slot] = in[base]
		st.vBufs[slot] = in[base+1]
		for w := range st.convs[slot] {
			st.convs[slot][w] = in[base+2+w]
		}
	}

	if err := m.buildStepTables(st); err != nil {
		return nil, err
	}
	defer st.freeTables()

	h, err := m.w.embedTokens.Lookup(in[0], m.b, m.s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: compiled embed: %w", err)
	}
	defer h.Free()
	h, err = m.b.Reshape(h, []int{1, 1, cfg.HiddenSize}, m.s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: compiled embed reshape: %w", err)
	}
	defer h.Free()
	h, err = m.o.rmsNorm(h, m.w.embedNorm, float32(cfg.RMSNormEPS))
	if err != nil {
		return nil, fmt.Errorf("inkling2: compiled embed norm: %w", err)
	}

	blocks, err := m.b.Zeros([]int{0, 1, 1, cfg.HiddenSize}, tensor.Float32, m.s)
	if err != nil {
		h.Free()
		return nil, fmt.Errorf("inkling2: compiled block init: %w", err)
	}

	run := func(layer int, messages tensor.Array, slot int) error {
		next, nb, err := m.compiledRunLayer(st, m.w.layers[layer], h, blocks, messages, slot)
		if err != nil {
			return err
		}
		h.Free()
		h = next
		if nb != nil {
			blocks.Free()
			blocks = nb
		}
		return nil
	}
	defer func() {
		h.Free()
		blocks.Free()
	}()

	for i := 0; i < cfg.CoreStart; i++ {
		if err := run(i, nil, i); err != nil {
			return nil, fmt.Errorf("inkling2: compiled layer %d: %w", i, err)
		}
	}

	// The state every core pass restarts from.
	preH := m.b.RetainArray(h)
	defer preH.Free()
	preBlocks := m.b.RetainArray(blocks)
	defer preBlocks.Free()
	preludeBlocks := blocks.Shape()[0]

	coreLen := cfg.CoreEnd - cfg.CoreStart
	var prevH, prevBlocks tensor.Array
	defer func() {
		freeArr(prevH)
		freeArr(prevBlocks)
	}()

	for pass := 0; pass < cfg.NumPasses; pass++ {
		if pass > 0 {
			h.Free()
			h = m.b.RetainArray(preH)
			blocks.Free()
			blocks = m.b.RetainArray(preBlocks)
		}
		for k := 0; k < coreLen; k++ {
			layer := cfg.CoreStart + k
			var messages tensor.Array
			if pass > 0 {
				if messages, err = m.messageInput(prevBlocks, prevH, k); err != nil {
					return nil, fmt.Errorf("inkling2: compiled messages %d/%d: %w", layer, pass, err)
				}
			}
			err := run(layer, messages, cfg.CoreStart+pass*coreLen+k)
			freeArr(messages)
			if err != nil {
				return nil, fmt.Errorf("inkling2: compiled layer %d pass %d: %w", layer, pass, err)
			}
		}
		if pass < cfg.NumPasses-1 {
			// Same message bank as the eager path: the prelude blocks and
			// the first block this pass appended are dropped.
			freeArr(prevH)
			freeArr(prevBlocks)
			prevH = m.b.RetainArray(h)
			bs := blocks.Shape()
			skip := min(preludeBlocks+1, bs[0])
			prevBlocks, err = m.b.Slice(blocks, []int{skip, 0, 0, 0}, bs, []int{1, 1, 1, 1}, m.s)
			if err != nil {
				return nil, fmt.Errorf("inkling2: compiled message block slice: %w", err)
			}
		}
	}

	postBase := cfg.CoreStart + cfg.NumPasses*coreLen
	for i := cfg.CoreEnd; i < cfg.NumHiddenLayers; i++ {
		if err := run(i, nil, postBase+i-cfg.CoreEnd); err != nil {
			return nil, fmt.Errorf("inkling2: compiled layer %d: %w", i, err)
		}
	}

	logits, err := m.logitsFromHidden(h, blocks, 1, nil)
	if err != nil {
		return nil, err
	}
	defer logits.Free()
	capped, err := m.o.softcap(logits, float32(cfg.FinalLogitSoftcapping))
	if err != nil {
		return nil, err
	}
	defer capped.Free()

	// An untouched slot's state may be the input array itself, and the shim
	// frees the inputs after the body returns, so each output takes its own
	// ref.
	outs := make([]*mlx.Array, 0, slotIO*slots+1)
	retain := func(a tensor.Array) *mlx.Array {
		return m.b.RetainArray(a).(*mlx.Array)
	}
	for slot := 0; slot < slots; slot++ {
		outs = append(outs, retain(st.kBufs[slot]), retain(st.vBufs[slot]))
		for _, w := range st.convs[slot] {
			outs = append(outs, retain(w))
		}
	}
	outs = append(outs, retain(capped))
	return outs, nil
}

// compiledState is the per-slot cache state during one body run. Every slot
// is replaced as its layer visit runs.
type compiledState struct {
	kBufs   []tensor.Array
	vBufs   []tensor.Array
	convs   []convWindows
	pos     tensor.Array
	ringPos tensor.Array // pos mod the local slots' ring length

	stepTables
}

// stepTables are the position-only tensors every layer visit reads. They
// depend on nothing but pos and the buffer sizes, so they are built once per
// step instead of once per visit. The full tables serve the full-attention
// slots, indexed by position; the ring tables serve the local slots, indexed
// by position mod ring length.
type stepTables struct {
	writeAt  tensor.Array // [1] int32, pos
	fullBand tensor.Array // [1,1,1,cap] additive causal mask
	distIdx  tensor.Array // [1,1,1,cap] int32 relative-bias column per key
	distMask tensor.Array // [1,1,1,cap] 1 where the distance is in range

	ringWriteAt tensor.Array // [1] int32, pos mod ring
	ringBand    tensor.Array // [1,1,1,ring] additive mask for unwritten slots
	ringDistIdx tensor.Array // [1,1,1,ring] int32 distance of each slot's key
	ringOnes    tensor.Array // [1,1,1,ring] all ones: every ring distance is in the bank

	// tau is the full-attention layers' log-scale factor at this step's
	// position, 1 + alpha*log(max((pos+1)/floor, 1)), as a [1] array. One
	// computation per step serves every q and rel clip that needs it.
	tau tensor.Array
}

func (t *stepTables) freeTables() {
	for _, a := range []tensor.Array{t.writeAt, t.fullBand, t.distIdx, t.distMask,
		t.ringWriteAt, t.ringBand, t.ringDistIdx, t.ringOnes, t.tau} {
		freeArr(a)
	}
}

// buildTau computes the full layers' log-scale factor for the step's
// position.
func (m *Model) buildTau(posFlat tensor.Array) (tensor.Array, error) {
	o := m.o
	shifted, err := m.b.Add(posFlat, o.scalar(1), m.s)
	if err != nil {
		return nil, err
	}
	defer shifted.Free()
	ratio, err := m.b.Divide(shifted, o.scalar(float32(m.cfg.LogScalingNFloor)), m.s)
	if err != nil {
		return nil, err
	}
	defer ratio.Free()
	clamped, err := m.b.Maximum(ratio, o.scalar(1), m.s)
	if err != nil {
		return nil, err
	}
	defer clamped.Free()
	lg, err := m.b.Log(clamped, m.s)
	if err != nil {
		return nil, err
	}
	defer lg.Free()
	scaled, err := m.b.Multiply(lg, o.scalar(float32(m.cfg.LogScalingAlpha)), m.s)
	if err != nil {
		return nil, err
	}
	defer scaled.Free()
	return m.b.Add(scaled, o.scalar(1), m.s)
}

func (m *Model) buildStepTables(st *compiledState) error {
	b, s := m.b, m.s
	posFlat, err := b.Reshape(st.pos, []int{1}, s)
	if err != nil {
		return err
	}
	defer posFlat.Free()

	capacity := m.cd.capacity
	st.writeAt = b.RetainArray(posFlat)
	if st.fullBand, err = m.causalBand(capacity, st.pos); err != nil {
		return err
	}

	// Distance for key j is pos-j; out of [0, extent) it gathers column 0
	// and is zeroed by distMask.
	rg, err := b.Arange(0, float64(capacity), 1, tensor.Int32, s)
	if err != nil {
		return err
	}
	defer rg.Free()
	extent := m.w.layers[0].attn.relProj.Shape()[1]
	dist, err := b.Subtract(posFlat, rg, s)
	if err != nil {
		return err
	}
	defer dist.Free()
	zero, err := b.NewArrayFromInt32([]int32{0}, []int{1})
	if err != nil {
		return err
	}
	defer zero.Free()
	hi, err := b.NewArrayFromInt32([]int32{int32(extent - 1)}, []int{1})
	if err != nil {
		return err
	}
	defer hi.Free()
	geLo, err := mlx.LessEqual(zero.(*mlx.Array), dist.(*mlx.Array), s.(*mlx.Stream))
	if err != nil {
		return err
	}
	defer geLo.Free()
	leHi, err := mlx.LessEqual(dist.(*mlx.Array), hi.(*mlx.Array), s.(*mlx.Stream))
	if err != nil {
		return err
	}
	defer leHi.Free()
	inRange, err := b.Multiply(geLo, leHi, s)
	if err != nil {
		return err
	}
	defer inRange.Free()
	idx, err := b.Where(inRange, dist, zero, s)
	if err != nil {
		return err
	}
	st.distIdx, err = b.Reshape(idx, []int{1, 1, 1, capacity}, s)
	idx.Free()
	if err != nil {
		return err
	}
	maskF, err := b.AsType(inRange, tensor.Float32, s)
	if err != nil {
		return err
	}
	st.distMask, err = b.Reshape(maskF, []int{1, 1, 1, capacity}, s)
	maskF.Free()
	if err != nil {
		return err
	}
	if st.tau, err = m.buildTau(posFlat); err != nil {
		return err
	}
	return m.buildRingTables(st, m.cd.ringLen, posFlat)
}

// buildRingTables builds the local slots' tables. Ring slot i holds the
// latest position congruent to i, at distance (ringPos-i) mod ring; it has
// been written once that distance is at most pos. The ring is never longer
// than the window, so every written slot is inside it.
func (m *Model) buildRingTables(st *compiledState, ring int, posFlat tensor.Array) error {
	b, s := m.b, m.s
	ringFlat, err := b.Reshape(st.ringPos, []int{1}, s)
	if err != nil {
		return err
	}
	defer ringFlat.Free()
	st.ringWriteAt = b.RetainArray(ringFlat)

	rg, err := b.Arange(0, float64(ring), 1, tensor.Int32, s)
	if err != nil {
		return err
	}
	defer rg.Free()
	raw, err := b.Subtract(ringFlat, rg, s)
	if err != nil {
		return err
	}
	defer raw.Free()
	minusOne, err := b.NewArrayFromInt32([]int32{-1}, []int{1})
	if err != nil {
		return err
	}
	defer minusOne.Free()
	ringArr, err := b.NewArrayFromInt32([]int32{int32(ring)}, []int{1})
	if err != nil {
		return err
	}
	defer ringArr.Free()
	wrapped, err := b.Add(raw, ringArr, s)
	if err != nil {
		return err
	}
	defer wrapped.Free()
	negative, err := mlx.LessEqual(raw.(*mlx.Array), minusOne.(*mlx.Array), s.(*mlx.Stream))
	if err != nil {
		return err
	}
	defer negative.Free()
	dist, err := b.Where(negative, wrapped, raw, s)
	if err != nil {
		return err
	}
	defer dist.Free()
	if st.ringDistIdx, err = b.Reshape(dist, []int{1, 1, 1, ring}, s); err != nil {
		return err
	}

	written, err := mlx.LessEqual(dist.(*mlx.Array), posFlat.(*mlx.Array), s.(*mlx.Stream))
	if err != nil {
		return err
	}
	defer written.Free()
	if st.ringBand, err = m.additiveMask(written, ring); err != nil {
		return err
	}
	if st.ringOnes, err = m.b.Zeros([]int{1, 1, 1, ring}, tensor.Float32, s); err != nil {
		return err
	}
	ones, err := m.b.Add(st.ringOnes, m.o.scalar(1), s)
	if err != nil {
		return err
	}
	st.ringOnes.Free()
	st.ringOnes = ones
	return nil
}
