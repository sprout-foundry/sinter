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
//	inputs  = ids [1,1], pos [1,1], then per slot (k, v, kvConv, postConv)
//	outputs = per slot (k, v, kvConv, postConv), then logits
//
// The four conv windows stay packed two-to-an-array, matching the eager
// path's layout so the cached state transfers directly.

// compiledDecode holds one model's compiled closure plus its per-slot state.
type compiledDecode struct {
	closure *mlx.Closure
	plain   *mlx.Closure

	// capacity is the fixed K/V length for every slot. Shapes are constant
	// for a whole generation; a change would recompile.
	capacity int

	kBufs, vBufs []tensor.Array // per slot, [1, kvHeads, capacity, headDim]
	kvConvs      []tensor.Array // per slot, [1, kernel-1, 2*kvDim]
	postConvs    []tensor.Array // per slot, [1, kernel-1, 2*hidden]

	backend tensor.Backend
	stream  tensor.Stream
	streamM *mlx.Stream
}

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
	cd := &compiledDecode{
		capacity:  roundUpTo(promptLen+maxTokens, compiledGrowStep),
		kBufs:     make([]tensor.Array, slots),
		vBufs:     make([]tensor.Array, slots),
		kvConvs:   make([]tensor.Array, slots),
		postConvs: make([]tensor.Array, slots),
		backend:   m.b,
		stream:    m.s,
		streamM:   m.s.(*mlx.Stream),
	}
	fail := func(err error) error {
		m.freeCompiledState(cd)
		return err
	}

	n := cache.CachedLen()
	for slot := 0; slot < slots; slot++ {
		layer, err := cache.Get(slot)
		if err != nil {
			return fail(err)
		}
		if layer == nil || layer.K == nil {
			return fail(fmt.Errorf("inkling2: compiled decode: slot %d has no K/V", slot))
		}
		shape := layer.K.Shape()
		padShape := []int{shape[0], shape[1], cd.capacity, shape[3]}
		kb, err := m.b.Zeros(padShape, layer.K.Dtype(), m.s)
		if err != nil {
			return fail(fmt.Errorf("inkling2: compiled decode: alloc k buf: %w", err))
		}
		vb, err := m.b.Zeros(padShape, layer.V.Dtype(), m.s)
		if err != nil {
			kb.Free()
			return fail(fmt.Errorf("inkling2: compiled decode: alloc v buf: %w", err))
		}
		if err := m.copyPrefillWindow(cd, slot, kb, vb, layer.K, layer.V, n); err != nil {
			return fail(err)
		}
		state, conv, err := cache.GetState(slot)
		if err != nil {
			return fail(err)
		}
		if state == nil || conv == nil {
			return fail(fmt.Errorf("inkling2: compiled decode: slot %d has no conv state", slot))
		}
		cd.kvConvs[slot] = m.b.RetainArray(state)
		cd.postConvs[slot] = m.b.RetainArray(conv)
	}

	inputs, err := m.compiledDecodePlaceholders(cd)
	if err != nil {
		return fail(err)
	}
	plain, err := mlx.NewClosure(func(in []*mlx.Array) ([]*mlx.Array, error) {
		return m.compiledDecodeBody(in)
	})
	if err != nil {
		freeArrays(inputs)
		return fail(fmt.Errorf("inkling2: compiled decode: new closure: %w", err))
	}

	// NO_SIMPLIFY keeps the eager op sequence, so the compiled path stays
	// bit-identical to eager and parity tests keep their meaning.
	if err := mlx.SetCompileMode(mlx.CompileModeNoSimplify); err != nil {
		plain.Free()
		freeArrays(inputs)
		return fail(fmt.Errorf("inkling2: compiled decode: set compile mode: %w", err))
	}
	compiled, err := plain.Compile(false)
	if err != nil {
		plain.Free()
		freeArrays(inputs)
		return fail(fmt.Errorf("inkling2: compiled decode: compile: %w", err))
	}
	cd.closure = compiled
	cd.plain = plain
	m.cd = cd

	// The first apply runs the trace on placeholder inputs. Its outputs are
	// discarded, but it must happen before the real loop so the first real
	// token is a pure replay.
	//
	// The state inputs are the model's own arrays, so the trace runs on
	// zero clones of the same shapes: applying it to the real state would
	// let the discarded outputs free arrays the model still owns.
	dummies := make([]*mlx.Array, 0, len(inputs))
	for _, a := range inputs {
		z, zerr := m.b.Zeros(a.Shape(), tensor.Dtype(a.Dtype()), m.s)
		if zerr != nil {
			freeArrays(inputs)
			freeArrays(dummies)
			return fail(fmt.Errorf("inkling2: compiled decode: trace dummy: %w", zerr))
		}
		dummies = append(dummies, z.(*mlx.Array))
	}
	outs, err := compiled.Apply(dummies)
	freeArrays(dummies)
	freeArrays(inputs)
	if err != nil {
		if ce := mlx.LastClosureError(); ce != nil {
			err = ce
		}
		m.ReleaseCompiledDecode()
		return fmt.Errorf("inkling2: compiled decode: trace apply: %w", err)
	}
	// The trace consumed the state arrays it was given and produced new
	// ones. The compiled step needs the prefill state intact, so rebuild it
	// from the cache rather than trusting anything the trace touched.
	freeArrays(outs)
	if err := m.reloadCompiledState(cd, cache, n); err != nil {
		m.ReleaseCompiledDecode()
		return fmt.Errorf("inkling2: compiled decode: reload state: %w", err)
	}
	return nil
}

// reloadCompiledState rebuilds cd's K/V and conv state from the cache after
// a trace pass has consumed the originals.
func (m *Model) reloadCompiledState(cd *compiledDecode, cache *llm.KVCache, n int) error {
	for slot := range cd.kBufs {
		layer, err := cache.Get(slot)
		if err != nil {
			return err
		}
		if layer == nil || layer.K == nil {
			return fmt.Errorf("slot %d has no K/V", slot)
		}
		shape := layer.K.Shape()
		padShape := []int{shape[0], shape[1], cd.capacity, shape[3]}
		kb, err := m.b.Zeros(padShape, layer.K.Dtype(), m.s)
		if err != nil {
			return err
		}
		vb, err := m.b.Zeros(padShape, layer.V.Dtype(), m.s)
		if err != nil {
			kb.Free()
			return err
		}
		if err := m.copyPrefillWindow(cd, slot, kb, vb, layer.K, layer.V, n); err != nil {
			return err
		}
		state, conv, err := cache.GetState(slot)
		if err != nil {
			return err
		}
		cd.kvConvs[slot] = m.b.RetainArray(state)
		cd.postConvs[slot] = m.b.RetainArray(conv)
	}
	return nil
}

// copyPrefillWindow copies a slot's populated K/V into the fresh
// fixed-capacity buffers and adopts the result. MLX arrays are
// value-semantics, so SliceUpdate returns new arrays.
func (m *Model) copyPrefillWindow(cd *compiledDecode, slot int, kb, vb, srcK, srcV tensor.Array, n int) error {
	defer kb.Free()
	defer vb.Free()
	shape := srcK.Shape()
	if n <= 0 || n > shape[2] {
		n = shape[2]
	}
	start := []int{0, 0, 0, 0}
	stop := []int{shape[0], shape[1], n, shape[3]}
	wk, err := m.b.SliceUpdate(kb, srcK, start, stop, m.s)
	if err != nil {
		return fmt.Errorf("inkling2: prefill copy k: %w", err)
	}
	wv, err := m.b.SliceUpdate(vb, srcV, start, stop, m.s)
	if err != nil {
		wk.Free()
		return fmt.Errorf("inkling2: prefill copy v: %w", err)
	}
	if err := wk.Eval(); err != nil {
		wk.Free()
		wv.Free()
		return fmt.Errorf("inkling2: prefill copy k eval: %w", err)
	}
	if err := wv.Eval(); err != nil {
		wk.Free()
		wv.Free()
		return fmt.Errorf("inkling2: prefill copy v eval: %w", err)
	}
	cd.kBufs[slot] = wk
	cd.vBufs[slot] = wv
	return nil
}

// compiledDecodePlaceholders allocates the trace inputs.
func (m *Model) compiledDecodePlaceholders(cd *compiledDecode) ([]*mlx.Array, error) {
	inputs := make([]*mlx.Array, 0, 2+4*len(cd.kBufs))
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
	for slot := range cd.kBufs {
		inputs = append(inputs,
			cd.kBufs[slot].(*mlx.Array), cd.vBufs[slot].(*mlx.Array),
			cd.kvConvs[slot].(*mlx.Array), cd.postConvs[slot].(*mlx.Array))
	}
	return inputs, nil
}

// ForwardDecodeCompiled runs one compiled decode step and returns the argmax
// next token as a [1,1] int64 array with AsyncEval already called.
func (m *Model) ForwardDecodeCompiled(tokenArr tensor.Array, pos int) (tensor.Array, error) {
	cd := m.cd
	if cd == nil || cd.closure == nil {
		return nil, fmt.Errorf("inkling2: compiled decode not prepared")
	}
	posArr, err := m.b.NewArrayFromInt32([]int32{int32(pos)}, []int{1, 1})
	if err != nil {
		return nil, fmt.Errorf("inkling2: compiled decode: pos array: %w", err)
	}
	defer posArr.Free()

	inputs := make([]*mlx.Array, 0, 2+4*len(cd.kBufs))
	inputs = append(inputs, tokenArr.(*mlx.Array), posArr.(*mlx.Array))
	for slot := range cd.kBufs {
		inputs = append(inputs,
			cd.kBufs[slot].(*mlx.Array), cd.vBufs[slot].(*mlx.Array),
			cd.kvConvs[slot].(*mlx.Array), cd.postConvs[slot].(*mlx.Array))
	}

	outs, err := cd.closure.Apply(inputs)
	if err != nil {
		return nil, fmt.Errorf("inkling2: compiled decode apply: %w", err)
	}
	want := 4*len(cd.kBufs) + 1 // state, then logits
	if len(outs) != want {
		freeArrays(outs)
		return nil, fmt.Errorf("inkling2: compiled decode: got %d outputs, want %d", len(outs), want)
	}

	idx := 0
	for slot := range cd.kBufs {
		cd.kBufs[slot].Free()
		cd.vBufs[slot].Free()
		cd.kvConvs[slot].Free()
		cd.postConvs[slot].Free()
		cd.kBufs[slot] = outs[idx]
		cd.vBufs[slot] = outs[idx+1]
		cd.kvConvs[slot] = outs[idx+2]
		cd.postConvs[slot] = outs[idx+3]
		idx += 4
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
	for slot := range cd.kBufs {
		freeArr(cd.kBufs[slot])
		freeArr(cd.vBufs[slot])
		freeArr(cd.kvConvs[slot])
		freeArr(cd.postConvs[slot])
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
