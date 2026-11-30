//go:build darwin && arm64 && cgo

// Compiled decode for lfm3: the single-token decode step traced once as an
// MLX closure and compiled, so every later token replays the cached Metal
// execution plan instead of re-walking the graph from Go.
//
// lfm3 interleaves two layer kinds, and each carries its own state. A conv
// layer keeps a [1, kernel-1, hidden] window of its last inputs; an
// attention layer keeps fixed-capacity K/V buffers written by an in-graph
// Where(arange(C) == pos) scatter. The closure takes every layer's state as
// an input and returns the updated state as outputs, so no host-side write
// happens between steps. Sliding-attention layers attend over the whole
// padded buffer behind a band mask rather than slicing K/V per step, which
// keeps every shape constant across the generation.
package lfm3

import (
	"fmt"
	"log"
	"os"
	"time"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

func debugCompiledDecode() bool { return os.Getenv("SINTER_LOCAL_DEBUG") == "1" }

// compiledGrowStep rounds the fixed K/V capacity up so a single capacity
// serves most generation budgets. Mirrors llm.kvGrowStep's granularity.
const compiledGrowStep = 256

// roundUpTo rounds n up to a multiple of m (m >= 1).
func roundUpTo(n, m int) int {
	if m < 1 {
		m = 1
	}
	return ((n + m - 1) / m) * m
}

// compiledDecode holds the compiled closure plus one state slot per layer.
// Slot i is the K/V pair for an attention layer or the conv window for a
// conv layer.
type compiledDecode struct {
	closure *mlx.Closure
	plain   *mlx.Closure // traced source; freed with the compiled closure
	// capacity is the per-layer sequence capacity. Shapes are constant for
	// the whole generation — a change would recompile.
	capacity int
	// convBufs[i] is layer i's conv window (nil for attention layers);
	// kBufs/vBufs hold the K/V buffers (nil for conv layers). They are
	// rewritten each step by adopting the closure's outputs.
	convBufs     []tensor.Array
	kBufs, vBufs []tensor.Array

	backend tensor.Backend
	streamM *mlx.Stream
}

// PrepareCompiledDecode sizes the state buffers from the just-prefilled
// cache, traces the decode-step closure, and compiles it. Runs once per
// generation, before the decode loop.
func (m *Model) PrepareCompiledDecode(promptLen, maxTokens int, cache *llm.KVCache) error {
	if m.cd != nil {
		m.ReleaseCompiledDecode()
	}
	if m.backend.Name() != "metal" {
		return fmt.Errorf("lfm3: compiled decode requires the MLX backend (got %q)", m.backend.Name())
	}

	cd := &compiledDecode{
		capacity: roundUpTo(promptLen+maxTokens, compiledGrowStep),
		convBufs: make([]tensor.Array, m.cfg.NumLayers),
		kBufs:    make([]tensor.Array, m.cfg.NumLayers),
		vBufs:    make([]tensor.Array, m.cfg.NumLayers),
		backend:  m.backend,
		streamM:  m.stream.(*mlx.Stream),
	}
	fail := func(err error) error {
		m.freeCompiledState(cd)
		return err
	}

	// promptLen is the authoritative token count: the eager cache's own
	// length bookkeeping can lag (CachedLen reports 0 right after a
	// Store-prefill), and its buffers are over-allocated past the real
	// tokens, so copying by buffer size would import garbage rows.
	for i := 0; i < m.cfg.NumLayers; i++ {
		if m.cfg.LayerTypes[i] == "conv" {
			if err := m.copyConvWindow(cd, i, cache); err != nil {
				return fail(err)
			}
			continue
		}
		layer, err := cache.Get(i)
		if err != nil {
			return fail(fmt.Errorf("lfm3: compiled decode: layer %d: %w", i, err))
		}
		if layer == nil || layer.K == nil || layer.V == nil {
			return fail(fmt.Errorf("lfm3: compiled decode: layer %d has no K/V", i))
		}
		if err := m.copyPrefillWindow(cd, i, layer.K, layer.V, promptLen); err != nil {
			return fail(err)
		}
	}

	// Trace inputs: dummy ids/pos plus the real (already materialized) state
	// buffers. The trace only consumes shapes; values are irrelevant.
	inputs, err := m.compiledDecodePlaceholders(cd)
	if err != nil {
		return fail(err)
	}
	plain, err := mlx.NewClosure(func(in []*mlx.Array) ([]*mlx.Array, error) {
		return m.compiledDecodeBody(cd, in)
	})
	if err != nil {
		for _, a := range inputs {
			a.Free()
		}
		return fail(fmt.Errorf("lfm3: compiled decode: new closure: %w", err))
	}
	// NO_SIMPLIFY+NO_FUSE: cache the scheduled execution plan (the CPU-side
	// win) but skip BOTH algebraic simplification (which can reorder
	// associativity and change bf16 rounding vs the eager op sequence) and
	// kernel fusion (which keeps fp32 intermediates where eager rounds to
	// bf16 between kernels). Either transform is enough to flip near-tie
	// argmax tokens and break parity with the eager decode path.
	if err := mlx.SetCompileMode(mlx.CompileModeNoSimplify); err != nil {
		plain.Free()
		for _, a := range inputs {
			a.Free()
		}
		return fail(fmt.Errorf("lfm3: compiled decode: set compile mode: %w", err))
	}
	compiled, err := plain.Compile(false) // fixed shapes by design
	if err != nil {
		plain.Free()
		for _, a := range inputs {
			a.Free()
		}
		return fail(fmt.Errorf("lfm3: compiled decode: compile: %w", err))
	}
	cd.closure = compiled
	cd.plain = plain
	m.cd = cd

	// The first apply runs the trace on placeholder inputs; its outputs are
	// discarded, but it must happen before the real loop so the first real
	// token is a pure replay. Swap the real buffers for zero clones so the
	// trace never touches them.
	dummies := make([]*mlx.Array, 0, len(inputs)-2)
	for _, a := range inputs[2:] {
		z, err := mlx.Zeros(a.Shape(), a.Dtype(), cd.streamM)
		if err != nil {
			for _, d := range dummies {
				d.Free()
			}
			inputs[0].Free()
			inputs[1].Free()
			m.ReleaseCompiledDecode()
			return fmt.Errorf("lfm3: compiled decode: trace dummy: %w", err)
		}
		dummies = append(dummies, z)
	}
	traceInputs := append([]*mlx.Array{inputs[0], inputs[1]}, dummies...)
	outs, err := compiled.Apply(traceInputs)
	for _, z := range dummies {
		z.Free()
	}
	// inputs[0:2] are the dummy ids/pos; inputs[2:] are the real state
	// buffers (owned by cd) and must NOT be freed here.
	inputs[0].Free()
	inputs[1].Free()
	if err != nil {
		m.ReleaseCompiledDecode()
		return fmt.Errorf("lfm3: compiled decode: trace apply: %w", err)
	}
	for _, o := range outs {
		o.Free()
	}
	return nil
}

// copyConvWindow takes a reference to a conv layer's sliding window in the
// eager cache for use as the closure's first input. MLX arrays are
// value-semantics and refcounted, so the closure never writes through to
// the cache: each step adopts a brand-new array from the closure's output.
func (m *Model) copyConvWindow(cd *compiledDecode, layerIdx int, cache *llm.KVCache) error {
	_, state, err := cache.GetState(layerIdx)
	if err != nil {
		return fmt.Errorf("lfm3: compiled decode: conv layer %d: %w", layerIdx, err)
	}
	if state == nil {
		return fmt.Errorf("lfm3: compiled decode: conv layer %d has no state", layerIdx)
	}
	w := m.backend.RetainArray(state)
	if err := w.Eval(); err != nil {
		w.Free()
		return fmt.Errorf("lfm3: compiled decode: conv state eval: %w", err)
	}
	cd.convBufs[layerIdx] = w
	return nil
}

// copyPrefillWindow copies an attention layer's populated window into fresh
// fixed-capacity K/V buffers and adopts them into cd.kBufs/vBufs.
func (m *Model) copyPrefillWindow(cd *compiledDecode, layerIdx int, srcK, srcV tensor.Array, n int) error {
	shape := srcK.Shape()
	if n < 0 || n > shape[2] {
		return fmt.Errorf("lfm3: compiled decode: layer %d holds %d keys, need %d", layerIdx, shape[2], n)
	}
	padShape := []int{shape[0], shape[1], cd.capacity, shape[3]}
	kb, err := m.backend.Zeros(padShape, srcK.Dtype(), m.stream)
	if err != nil {
		return fmt.Errorf("lfm3: compiled decode: alloc k buf: %w", err)
	}
	vb, err := m.backend.Zeros(padShape, srcV.Dtype(), m.stream)
	if err != nil {
		kb.Free()
		return fmt.Errorf("lfm3: compiled decode: alloc v buf: %w", err)
	}
	// The eager cache may be over-allocated (AppendWindow grows it past the
	// real tokens), so narrow the source to its first n rows first: MLX
	// requires the update to match the written region exactly.
	srcKn, err := m.narrowRows(srcK, n)
	if err != nil {
		kb.Free()
		vb.Free()
		return err
	}
	defer srcKn.Free()
	srcVn, err := m.narrowRows(srcV, n)
	if err != nil {
		kb.Free()
		vb.Free()
		return err
	}
	defer srcVn.Free()
	start := []int{0, 0, 0, 0}
	stop := []int{shape[0], shape[1], n, shape[3]}
	wk, err := m.sliceUpdateEval(kb, srcKn, start, stop)
	if err != nil {
		kb.Free()
		vb.Free()
		return fmt.Errorf("lfm3: compiled decode: prefill copy k: %w", err)
	}
	wv, err := m.sliceUpdateEval(vb, srcVn, start, stop)
	if err != nil {
		wk.Free()
		kb.Free()
		vb.Free()
		return fmt.Errorf("lfm3: compiled decode: prefill copy v: %w", err)
	}
	kb.Free()
	vb.Free()
	kb, vb = wk, wv
	cd.kBufs[layerIdx] = kb
	cd.vBufs[layerIdx] = vb
	return nil
}

// narrowRows returns a view of a [B, H, T, D] array's first n rows on the
// sequence axis (caller-owned).
func (m *Model) narrowRows(a tensor.Array, n int) (tensor.Array, error) {
	shape := a.Shape()
	if n == shape[2] {
		return m.backend.RetainArray(a), nil
	}
	return m.backend.Slice(a, []int{0, 0, 0, 0}, []int{shape[0], shape[1], n, shape[3]}, []int{1, 1, 1, 1}, m.stream)
}

// sliceUpdateEval writes src into dst[start:stop] and evaluates the result.
// MLX arrays are value-semantics: SliceUpdate returns a new array carrying
// the write, so the caller must adopt the returned array, not expect dst to
// change. Returns the array to keep; on error dst is left untouched.
func (m *Model) sliceUpdateEval(dst, src tensor.Array, start, stop []int) (tensor.Array, error) {
	out, err := m.backend.SliceUpdate(dst, src, start, stop, m.stream)
	if err != nil {
		return nil, err
	}
	if err := out.Eval(); err != nil {
		out.Free()
		return nil, err
	}
	return out, nil
}

// compiledDecodePlaceholders allocates the trace inputs: dummy ids/pos plus
// the real state buffers (already evaluated by prefill).
func (m *Model) compiledDecodePlaceholders(cd *compiledDecode) ([]*mlx.Array, error) {
	inputs := make([]*mlx.Array, 0, 2+m.cfg.NumLayers)
	ids, err := m.backend.NewArrayFromInt64([]int64{0}, []int{1, 1})
	if err != nil {
		return nil, err
	}
	inputs = append(inputs, ids.(*mlx.Array))
	pos, err := m.backend.NewArrayFromInt32([]int32{0}, []int{1})
	if err != nil {
		ids.Free()
		return nil, err
	}
	inputs = append(inputs, pos.(*mlx.Array))
	for i := 0; i < m.cfg.NumLayers; i++ {
		if m.cfg.LayerTypes[i] == "conv" {
			if cd.convBufs[i] == nil {
				for _, a := range inputs {
					a.Free()
				}
				return nil, fmt.Errorf("lfm3: compiled decode: conv layer %d has no state", i)
			}
			inputs = append(inputs, cd.convBufs[i].(*mlx.Array))
			continue
		}
		if cd.kBufs[i] == nil || cd.vBufs[i] == nil {
			for _, a := range inputs {
				a.Free()
			}
			return nil, fmt.Errorf("lfm3: compiled decode: layer %d has no state", i)
		}
		inputs = append(inputs, cd.kBufs[i].(*mlx.Array), cd.vBufs[i].(*mlx.Array))
	}
	return inputs, nil
}

// compiledInputCount is the number of closure inputs: ids, pos, then one
// array per conv layer and two per attention layer.
func (m *Model) compiledInputCount() int {
	n := 2
	for _, t := range m.cfg.LayerTypes {
		if t == "conv" {
			n++
		} else {
			n += 2
		}
	}
	return n
}

// compiledOutputCount is the number of closure outputs: the updated state
// (same layout as the inputs after pos) plus the final logits.
func (m *Model) compiledOutputCount() int {
	return m.compiledInputCount() - 2 + 1
}

// ForwardDecodeCompiled runs one compiled decode step: applies the closure
// on the current state, adopts the updated state, and returns the argmax
// next token as a [1,1] int64 array with AsyncEval already called (same
// contract as ForwardDecodeArgmaxArray). tokenArr is borrowed — the caller
// owns it.
func (m *Model) ForwardDecodeCompiled(tokenArr tensor.Array, pos int) (tensor.Array, error) {
	t0 := time.Now()
	cd := m.cd
	if cd == nil || cd.closure == nil {
		return nil, fmt.Errorf("lfm3: compiled decode not prepared")
	}
	posArr, err := m.backend.NewArrayFromInt32([]int32{int32(pos)}, []int{1})
	if err != nil {
		return nil, fmt.Errorf("lfm3: compiled decode: pos array: %w", err)
	}
	inputs := make([]*mlx.Array, 0, m.compiledInputCount())
	inputs = append(inputs, tokenArr.(*mlx.Array), posArr.(*mlx.Array))
	for i := 0; i < m.cfg.NumLayers; i++ {
		if m.cfg.LayerTypes[i] == "conv" {
			inputs = append(inputs, cd.convBufs[i].(*mlx.Array))
			continue
		}
		inputs = append(inputs, cd.kBufs[i].(*mlx.Array), cd.vBufs[i].(*mlx.Array))
	}

	outs, err := cd.closure.Apply(inputs)
	posArr.Free()
	if err != nil {
		return nil, fmt.Errorf("lfm3: compiled decode apply: %w", err)
	}
	applyDone := time.Now()
	if debugCompiledDecode() {
		log.Printf("lfm3: compiled apply done (%d outputs) in %.3fs", len(outs), applyDone.Sub(t0).Seconds())
	}
	if want := m.compiledOutputCount(); len(outs) != want {
		for _, o := range outs {
			o.Free()
		}
		return nil, fmt.Errorf("lfm3: compiled decode: got %d outputs, want %d", len(outs), want)
	}

	// Adopt the updated state: the closure outputs the new buffers, so swap
	// them in and free the previous arrays. The lazy outputs hold their own
	// refs, so dropping our wrapper is safe.
	idx := 0
	for i := 0; i < m.cfg.NumLayers; i++ {
		if m.cfg.LayerTypes[i] == "conv" {
			cd.convBufs[i].Free()
			cd.convBufs[i] = outs[idx]
			idx++
			continue
		}
		cd.kBufs[i].Free()
		cd.vBufs[i].Free()
		cd.kBufs[i] = outs[idx]
		cd.vBufs[i] = outs[idx+1]
		idx += 2
	}
	logits := outs[idx]

	// [1,1,vocab] argmax → [1,1] int64, dispatched without readback — same
	// tail as ForwardDecodeArgmaxArray.
	idxArr, err := mlx.ArgMax(logits, false, cd.streamM)
	logits.Free()
	if err != nil {
		return nil, fmt.Errorf("lfm3: compiled decode argmax: %w", err)
	}
	idx64, err := mlx.AsType(idxArr, mlx.Int64, cd.streamM)
	idxArr.Free()
	if err != nil {
		return nil, fmt.Errorf("lfm3: compiled decode argmax cast: %w", err)
	}
	next, err := mlx.Reshape(idx64, []int{1, 1}, cd.streamM)
	idx64.Free()
	if err != nil {
		return nil, fmt.Errorf("lfm3: compiled decode argmax reshape: %w", err)
	}
	if err := next.AsyncEval(); err != nil {
		next.Free()
		return nil, fmt.Errorf("lfm3: compiled decode async eval: %w", err)
	}
	if debugCompiledDecode() {
		log.Printf("lfm3: compiled step pos=%d total=%.3fs (apply=%.3f tail=%.3f)",
			pos, time.Since(t0).Seconds(), applyDone.Sub(t0).Seconds(), time.Since(applyDone).Seconds())
	}
	return next, nil
}

// ReleaseCompiledDecode frees the compiled closure and all owned state.
func (m *Model) ReleaseCompiledDecode() {
	if m.cd == nil {
		return
	}
	m.freeCompiledState(m.cd)
	m.cd = nil
}

func (m *Model) freeCompiledState(cd *compiledDecode) {
	if cd.closure != nil {
		cd.closure.Free()
		cd.closure = nil
	}
	if cd.plain != nil {
		cd.plain.Free()
		cd.plain = nil
	}
	for i := range cd.convBufs {
		freeArr(cd.convBufs[i])
		cd.convBufs[i] = nil
		freeArr(cd.kBufs[i])
		cd.kBufs[i] = nil
		freeArr(cd.vBufs[i])
		cd.vBufs[i] = nil
	}
}
