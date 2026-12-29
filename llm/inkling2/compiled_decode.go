//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// Compiled decode traces the whole single-token step as one MLX closure and
// replays the cached Metal execution plan, instead of re-walking the graph
// from Go on every token. Profiling the eager path put 51% of decode time in
// KVCache.FlushPending — the C-side trace and schedule of the ~192 arrays a
// looped decoder queues per token — so removing the per-token walk is the
// only change that moves throughput materially.
//
// The loop passes are unrolled, so every layer visit has its own cache slot
// and its own traced ops. The KV cache's per-slot state becomes explicit
// closure I/O, with K/V at a fixed capacity so shapes stay constant:
//
//	inputs  = ids [1,1], pos [1,1], pos mod ringLen [1,1],
//	          then per slot (k, v, 4 conv windows)
//	outputs = per slot (k, v, 4 conv windows), then logits
//
// The eager cache packs the four conv windows two to an array; the closure
// carries them separately, so a step never splits or re-joins them.

// compiledDecode holds one model's compiled closure plus its per-slot state.
type compiledDecode struct {
	closure *mlx.Closure
	plain   *mlx.Closure

	// capacity is the K/V length of the full-attention slots. Every step
	// attends over all of it, so it starts a little past the prompt and
	// grows (recompiling) only when the reply reaches it; limit is the
	// most the generation budget can need.
	capacity int
	limit    int

	// ringLen is the K/V length of the local-layer slots. A local layer
	// only sees its window, so its slots are rings indexed by pos mod
	// ringLen instead of buffers that grow with the context.
	ringLen int
	local   []bool // per slot, true for a local-layer visit

	// per slot, [1, kvHeads, capacity or ringLen, headDim], or grouped int8
	// (kernels_kvq8.go) for a full-attention slot of attnWideKeys or more
	kBufs, vBufs []tensor.Array
	convs        []convWindows // per slot

	backend tensor.Backend
	stream  tensor.Stream
	streamM *mlx.Stream
}

// compiledKVDtype is the compiled decode step's K/V buffer dtype for an
// fp32 prefill cache. K is L2-clipped and V RMS-normalized, so fp16 holds
// them, and it halves the attention's reads, which grow with the context.
var compiledKVDtype = tensor.Float16

// PrepareCompiledDecode sizes the fixed-shape buffers from the just-prefilled
// cache, traces the decode step, and compiles it.
func (m *Model) PrepareCompiledDecode(promptLen, maxTokens int, cache *llm.KVCache) error {
	if m.cd != nil {
		m.ReleaseCompiledDecode()
	}
	if !m.b.Available() || m.b.Name() != "metal" {
		return fmt.Errorf("inkling2: compiled decode requires the MLX backend (got %q)", m.b.Name())
	}

	slots := m.CacheSlots()
	limit := roundUpTo(promptLen+maxTokens, compiledGrowStep)
	cd := &compiledDecode{
		capacity: initialCapacity(promptLen, limit, localWindow(true, m.cfg)),
		limit:    limit,
		kBufs:    make([]tensor.Array, slots),
		vBufs:    make([]tensor.Array, slots),
		convs:    make([]convWindows, slots),
		local:    make([]bool, slots),
		backend:  m.b,
		stream:   m.s,
		streamM:  m.s.(*mlx.Stream),
	}
	fail := func(err error) error {
		m.freeCompiledState(cd)
		return err
	}

	cd.ringLen = min(cd.capacity, localWindow(true, m.cfg))
	for _, v := range m.visits() {
		cd.local[v.slot] = m.cfg.LocalLayer[v.layer]
	}
	if err := m.loadCompiledState(cd, cache); err != nil {
		return fail(err)
	}

	m.cd = cd
	if err := m.compileDecodeClosure(cd); err != nil {
		m.ReleaseCompiledDecode()
		return err
	}
	return nil
}

// loadCompiledState fills cd's K/V buffers and conv windows from the
// prefilled cache.
func (m *Model) loadCompiledState(cd *compiledDecode, cache *llm.KVCache) error {
	n := cache.CachedLen()
	for slot := range cd.kBufs {
		layer, err := cache.Get(slot)
		if err != nil {
			return err
		}
		if layer == nil || layer.K == nil {
			return fmt.Errorf("inkling2: compiled decode: slot %d has no K/V", slot)
		}
		if err := m.copyPrefillWindow(cd, slot, layer.K, layer.V, n, cache.Offset(slot)); err != nil {
			return err
		}
		state, conv, err := cache.GetState(slot)
		if err != nil {
			return err
		}
		if state == nil || conv == nil {
			return fmt.Errorf("inkling2: compiled decode: slot %d has no conv state", slot)
		}
		if cd.convs[slot], err = m.unpackConvWindows(state, conv); err != nil {
			return err
		}
	}
	return nil
}

// copyPrefillWindow copies a slot's cached positions [0, n) into fresh
// fixed-size buffers and adopts them; the slot's arrays hold positions from
// offset on. A ring slot keeps only the last ringLen positions, each at
// index pos mod ringLen; a local slot's cache has already dropped the ones
// before that, apart from the oldest, which the first step overwrites.
func (m *Model) copyPrefillWindow(cd *compiledDecode, slot int, srcK, srcV tensor.Array, n, offset int) error {
	shape := srcK.Shape()
	size := cd.capacity
	if cd.local[slot] {
		size = cd.ringLen
	}
	from := max(n-size, offset)
	// Each span is a run of positions that is contiguous in the buffer:
	// [from, n) wraps the ring at most once.
	type span struct{ from, to int }
	split := min(n, (from/size+1)*size)
	spans := []span{{from, split}, {split, n}}

	if kvQ8For(cd.local[slot], cd.capacity) {
		return m.packPrefillWindow(cd, slot, srcK, srcV, from, n, offset)
	}
	bufs := [2]tensor.Array{}
	for i, src := range []tensor.Array{srcK, srcV} {
		dt := src.Dtype()
		if src.Dtype() == tensor.Float32 {
			dt = compiledKVDtype
		}
		buf, err := m.b.Zeros([]int{shape[0], shape[1], size, shape[3]}, dt, m.s)
		if err != nil {
			freeArr(bufs[0])
			return fmt.Errorf("inkling2: compiled decode: alloc kv buf: %w", err)
		}
		for _, sp := range spans {
			if sp.to <= sp.from {
				continue
			}
			part, err := m.b.Slice(src, []int{0, 0, sp.from - offset, 0}, []int{shape[0], shape[1], sp.to - offset, shape[3]}, []int{1, 1, 1, 1}, m.s)
			if err == nil && dt != src.Dtype() {
				cast, cerr := m.b.AsType(part, dt, m.s)
				part.Free()
				part, err = cast, cerr
			}
			if err != nil {
				buf.Free()
				freeArr(bufs[0])
				return fmt.Errorf("inkling2: prefill copy slice: %w", err)
			}
			at := sp.from % size
			next, err := m.b.SliceUpdate(buf, part, []int{0, 0, at, 0}, []int{shape[0], shape[1], at + sp.to - sp.from, shape[3]}, m.s)
			part.Free()
			buf.Free()
			if err != nil {
				freeArr(bufs[0])
				return fmt.Errorf("inkling2: prefill copy: %w", err)
			}
			buf = next
		}
		if n <= from {
			// Nothing was copied: write a zero row so the buffer is
			// allocated rather than a broadcast zero, which the in-place
			// row write needs.
			if buf, err = m.materializeZeros(buf); err != nil {
				freeArr(bufs[0])
				return fmt.Errorf("inkling2: compiled decode: alloc kv buf: %w", err)
			}
		}
		if err := buf.Eval(); err != nil {
			buf.Free()
			freeArr(bufs[0])
			return fmt.Errorf("inkling2: prefill copy eval: %w", err)
		}
		bufs[i] = buf
	}
	cd.kBufs[slot], cd.vBufs[slot] = bufs[0], bufs[1]
	return nil
}

// packPrefillWindow is copyPrefillWindow for a full-attention slot in
// int8: positions [from, n) go to the same positions of the buffer.
func (m *Model) packPrefillWindow(cd *compiledDecode, slot int, srcK, srcV tensor.Array, from, n, offset int) error {
	shape := srcK.Shape()
	bufs := [2]tensor.Array{}
	for i, src := range []tensor.Array{srcK, srcV} {
		var part tensor.Array
		var err error
		at := from
		if n > from {
			part, err = m.b.Slice(src, []int{0, 0, from - offset, 0}, []int{shape[0], shape[1], n - offset, shape[3]}, []int{1, 1, 1, 1}, m.s)
		} else {
			// Nothing to copy: one zero row packs an all-zero buffer.
			at = cd.capacity - 1
			part, err = m.b.Zeros([]int{shape[0], shape[1], 1, shape[3]}, src.Dtype(), m.s)
		}
		if err != nil {
			freeArr(bufs[0])
			return fmt.Errorf("inkling2: prefill copy slice: %w", err)
		}
		buf, err := m.packKVQ8(part, cd.capacity, at)
		part.Free()
		if err == nil {
			err = buf.Eval()
		}
		if err != nil {
			freeArr(buf)
			freeArr(bufs[0])
			return fmt.Errorf("inkling2: prefill pack: %w", err)
		}
		bufs[i] = buf
	}
	cd.kBufs[slot], cd.vBufs[slot] = bufs[0], bufs[1]
	return nil
}

// materializeZeros turns a broadcast zero buffer [1, heads, len, D] into an
// allocated one, consuming buf.
func (m *Model) materializeZeros(buf tensor.Array) (tensor.Array, error) {
	shape := buf.Shape()
	row, err := m.b.Zeros([]int{shape[0], shape[1], 1, shape[3]}, buf.Dtype(), m.s)
	if err != nil {
		buf.Free()
		return nil, err
	}
	out, err := m.b.SliceUpdate(buf, row, []int{0, 0, 0, 0}, []int{shape[0], shape[1], 1, shape[3]}, m.s)
	row.Free()
	buf.Free()
	return out, err
}

// compiledDecodePlaceholders allocates the trace inputs.
func (m *Model) compiledDecodePlaceholders(cd *compiledDecode) ([]*mlx.Array, error) {
	inputs := make([]*mlx.Array, 0, compiledLeadIO+slotIO*len(cd.kBufs))
	ids, err := m.b.NewArrayFromInt64([]int64{0}, []int{1, 1})
	if err != nil {
		return nil, err
	}
	inputs = append(inputs, ids.(*mlx.Array))
	pos, err := m.b.NewArrayFromInt32([]int32{0}, []int{1, 1})
	if err != nil {
		freeArrays(inputs)
		return nil, err
	}
	inputs = append(inputs, pos.(*mlx.Array))
	ringPos, err := m.b.NewArrayFromInt32([]int32{0}, []int{1, 1})
	if err != nil {
		freeArrays(inputs)
		return nil, err
	}
	inputs = append(inputs, ringPos.(*mlx.Array))
	for slot := range cd.kBufs {
		inputs = append(inputs, cd.kBufs[slot].(*mlx.Array), cd.vBufs[slot].(*mlx.Array))
		for _, w := range cd.convs[slot] {
			inputs = append(inputs, w.(*mlx.Array))
		}
	}
	return inputs, nil
}

// ForwardDecodeCompiled runs one compiled decode step and returns the argmax
// next token as a [1,1] int64 array with AsyncEval already called.
// compiledStepHook, when set, is called once per compiled decode step (tests).
var compiledStepHook func()

func (m *Model) ForwardDecodeCompiled(tokenArr tensor.Array, pos int) (tensor.Array, error) {
	cd := m.cd
	if cd == nil || cd.closure == nil {
		return nil, fmt.Errorf("inkling2: compiled decode not prepared")
	}
	if compiledStepHook != nil {
		compiledStepHook()
	}
	if pos >= cd.capacity {
		if err := m.growCompiledDecode(pos); err != nil {
			return nil, err
		}
	}
	posArr, err := m.b.NewArrayFromInt32([]int32{int32(pos)}, []int{1, 1})
	if err != nil {
		return nil, fmt.Errorf("inkling2: compiled decode: pos array: %w", err)
	}
	defer posArr.Free()
	ringArr, err := m.b.NewArrayFromInt32([]int32{int32(pos % cd.ringLen)}, []int{1, 1})
	if err != nil {
		return nil, fmt.Errorf("inkling2: compiled decode: ring pos array: %w", err)
	}
	defer ringArr.Free()

	inputs := make([]*mlx.Array, 0, compiledLeadIO+slotIO*len(cd.kBufs))
	inputs = append(inputs, tokenArr.(*mlx.Array), posArr.(*mlx.Array), ringArr.(*mlx.Array))
	for slot := range cd.kBufs {
		inputs = append(inputs, cd.kBufs[slot].(*mlx.Array), cd.vBufs[slot].(*mlx.Array))
		for _, w := range cd.convs[slot] {
			inputs = append(inputs, w.(*mlx.Array))
		}
	}

	outs, err := cd.closure.Apply(inputs)
	if err != nil {
		return nil, fmt.Errorf("inkling2: compiled decode apply: %w", err)
	}
	want := slotIO*len(cd.kBufs) + 1 // state, then logits
	if len(outs) != want {
		freeArrays(outs)
		return nil, fmt.Errorf("inkling2: compiled decode: got %d outputs, want %d", len(outs), want)
	}
	// mlx_closure_apply returns lazy outputs. The next step reads these
	// arrays as its inputs, and the write-back below frees the inputs it
	// replaces, so materialize every output first: the state must not stay a
	// pending graph over arrays this step is about to release. One batched
	// async eval, no readback.
	if err := mlx.AsyncEvalBatch(outs); err != nil {
		freeArrays(outs)
		return nil, fmt.Errorf("inkling2: compiled decode eval: %w", err)
	}

	idx := 0
	for slot := range cd.kBufs {
		cd.kBufs[slot].Free()
		cd.vBufs[slot].Free()
		cd.kBufs[slot] = outs[idx]
		cd.vBufs[slot] = outs[idx+1]
		for w := range cd.convs[slot] {
			cd.convs[slot][w].Free()
			cd.convs[slot][w] = outs[idx+2+w]
		}
		idx += slotIO
	}
	logits := outs[idx]

	idxArr, err := mlx.ArgMax(logits, false, cd.streamM)
	logits.Free()
	if err != nil {
		return nil, fmt.Errorf("inkling2: compiled decode argmax: %w", err)
	}
	idx64, err := mlx.AsType(idxArr, mlx.Int64, cd.streamM)
	idxArr.Free()
	if err != nil {
		return nil, fmt.Errorf("inkling2: compiled decode argmax cast: %w", err)
	}
	next, err := mlx.Reshape(idx64, []int{1, 1}, cd.streamM)
	idx64.Free()
	if err != nil {
		return nil, fmt.Errorf("inkling2: compiled decode argmax reshape: %w", err)
	}
	if err := next.AsyncEval(); err != nil {
		next.Free()
		return nil, fmt.Errorf("inkling2: compiled decode async eval: %w", err)
	}
	return next, nil
}

// ReleaseCompiledDecode frees the compiled closure and all owned state.
func (m *Model) ReleaseCompiledDecode() {
	m.ReleaseCompiledVerify()
	if m.cd == nil {
		return
	}
	m.freeCompiledState(m.cd)
	m.cd = nil
}

// compiledDecodeMaxPromptTokens caps the compiled step by the memory its
// fixed-shape buffers cost rather than by the engine's default cutoff, which
// was sized for an architecture that stages far more state per step. Only
// the full-attention slots grow with the prompt (local slots are rings): 32
// KB per token in fp16, so this bound, past the engine's context cap, holds
// their buffers to about 4 GB.
const compiledDecodeMaxPromptTokens = 131072

func (m *Model) CompiledDecodeMaxPromptTokens() int { return compiledDecodeMaxPromptTokens }

func (m *Model) freeCompiledState(cd *compiledDecode) {
	if cd.closure != nil {
		cd.closure.Free()
		cd.closure = nil
	}
	if cd.plain != nil {
		cd.plain.Free()
		cd.plain = nil
	}
	for slot := range cd.kBufs {
		freeArr(cd.kBufs[slot])
		freeArr(cd.vBufs[slot])
		for _, w := range cd.convs[slot] {
			freeArr(w)
		}
	}
}

func freeArrays(as []*mlx.Array) {
	for _, a := range as {
		if a != nil {
			a.Free()
		}
	}
}

// compiledGrowStep rounds the fixed K/V capacity up so one capacity serves
// most generation budgets. Mirrors the eager cache's growth granularity.
const compiledGrowStep = 256

func roundUpTo(n, m int) int {
	if m < 1 {
		m = 1
	}
	return ((n + m - 1) / m) * m
}

// convWindows are one slot's conv states: k_sconv, v_sconv, post-attention,
// post-MLP, each [1, kernel-1, channels].
type convWindows [4]tensor.Array

// slotIO is the number of closure inputs (and outputs) per slot, after the
// compiledLeadIO leading inputs (ids, pos, pos mod ringLen).
const (
	slotIO         = 2 + len(convWindows{})
	compiledLeadIO = 3
)

// unpackConvWindows splits the eager cache's packed (k|v) and (attn|mlp)
// states into separate windows.
func (m *Model) unpackConvWindows(kv, post tensor.Array) (convWindows, error) {
	var w convWindows
	for i, src := range []struct {
		packed tensor.Array
		half   int
	}{{kv, 0}, {kv, 1}, {post, 0}, {post, 1}} {
		var err error
		w[i], err = m.halfConv(src.packed, src.half)
		if err == nil {
			err = w[i].Eval()
		}
		if err != nil {
			for _, a := range w {
				freeArr(a)
			}
			return convWindows{}, fmt.Errorf("inkling2: compiled decode: unpack conv state: %w", err)
		}
	}
	return w, nil
}
