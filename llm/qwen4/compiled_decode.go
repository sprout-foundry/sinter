//go:build darwin && arm64 && cgo

package qwen4

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// PrepareCompiledDecode sizes the K/V buffers, seeds them from the prefilled
// cache and compiles the decode step. promptLen is the number of tokens
// already cached; promptLen+maxTokens bounds the capacity.
func (m *Model) PrepareCompiledDecode(promptLen, maxTokens int, cache *llm.KVCache) error {
	if m.cd != nil {
		m.ReleaseCompiledDecode()
	}
	if !m.b.Available() || m.b.Name() != "metal" {
		return fmt.Errorf("qwen4: compiled decode requires the MLX backend (got %q)", m.b.Name())
	}
	cd := &compiledDecode{
		cap:    roundUpCap(promptLen + maxTokens),
		stream: m.s.(*mlx.Stream),
	}
	fail := func(err error) error {
		cd.free()
		return err
	}
	if err := m.buildSlots(cd, cache, promptLen); err != nil {
		return fail(err)
	}
	for i := range m.w.layers {
		if p := m.w.layers[i].ple; p != nil {
			th, err := newTensorHash(p.hash)
			if err != nil {
				return fail(fmt.Errorf("qwen4: compiled decode: hash: %w", err))
			}
			cd.hashes = append(cd.hashes, th)
		}
	}
	m.cd = cd

	plain, err := mlx.NewClosure(func(in []*mlx.Array) ([]*mlx.Array, error) {
		return m.compiledBody(in)
	})
	if err != nil {
		m.ReleaseCompiledDecode()
		return fmt.Errorf("qwen4: compiled decode: new closure: %w", err)
	}
	// NO_SIMPLIFY keeps the eager op sequence, so the compiled path stays
	// bit-identical to eager and parity tests keep their meaning.
	if err := mlx.SetCompileMode(mlx.CompileModeNoSimplify); err != nil {
		plain.Free()
		m.ReleaseCompiledDecode()
		return fmt.Errorf("qwen4: compiled decode: set compile mode: %w", err)
	}
	compiled, err := plain.Compile(false)
	if err != nil {
		plain.Free()
		m.ReleaseCompiledDecode()
		return fmt.Errorf("qwen4: compiled decode: compile: %w", err)
	}
	cd.plain = plain
	cd.closure = compiled

	// The first apply runs the trace. It gets zero clones of the real
	// state's shapes: applying it to the state itself would let the
	// discarded outputs free arrays the model still owns.
	dummies, err := m.traceInputs()
	if err != nil {
		m.ReleaseCompiledDecode()
		return fmt.Errorf("qwen4: compiled decode: trace inputs: %w", err)
	}
	outs, err := compiled.Apply(dummies)
	freeMLX(dummies)
	if err != nil {
		if ce := mlx.LastClosureError(); ce != nil {
			err = ce
		}
		m.ReleaseCompiledDecode()
		return fmt.Errorf("qwen4: compiled decode: trace apply: %w", err)
	}
	freeMLX(outs)
	return nil
}

// buildSlots allocates one state pair per layer in closure input order and
// seeds it from the prefilled cache.
func (m *Model) buildSlots(cd *compiledDecode, cache *llm.KVCache, promptLen int) error {
	n := promptLen
	for i := range m.w.layers {
		l := &m.w.layers[i]
		if l.ple != nil {
			ctx, conv, err := cache.GetState(l.ple.slot)
			if err != nil {
				return err
			}
			if ctx == nil || conv == nil {
				return fmt.Errorf("qwen4: compiled decode: PLE layer %d has no state", i)
			}
			cd.slots = append(cd.slots, [2]*mlx.Array{ctx.(*mlx.Array), conv.(*mlx.Array)})
			cd.kinds = append(cd.kinds, kindPLE)
		}
		if l.linearAttn != nil {
			state, conv, err := cache.GetState(i)
			if err != nil {
				return err
			}
			if state == nil || conv == nil {
				return fmt.Errorf("qwen4: compiled decode: DeltaNet layer %d has no state", i)
			}
			cd.slots = append(cd.slots, [2]*mlx.Array{state.(*mlx.Array), conv.(*mlx.Array)})
			cd.kinds = append(cd.kinds, kindDelta)
		} else {
			cl, err := cache.Get(i)
			if err != nil {
				return err
			}
			if cl == nil {
				return fmt.Errorf("qwen4: compiled decode: attention layer %d has no cache entry", i)
			}
			k, v, err := m.seedKV(cl.K, cl.V, n, cache.Offset(i), cd.cap)
			if err != nil {
				return err
			}
			cd.slots = append(cd.slots, [2]*mlx.Array{k, v})
			cd.kinds = append(cd.kinds, kindKV)
		}
	}
	return nil
}

// seedKV copies a layer's prefilled K/V into a fixed-capacity buffer.
func (m *Model) seedKV(srcK, srcV tensor.Array, n, offset, capacity int) (*mlx.Array, *mlx.Array, error) {
	if srcK == nil || srcV == nil {
		return nil, nil, fmt.Errorf("qwen4: compiled decode: nil K/V (K=%T V=%T)", srcK, srcV)
	}
	shape := srcK.Shape()
	bufShape := []int{shape[0], shape[1], capacity, shape[3]}
	kb, err := m.b.Zeros(bufShape, srcK.Dtype(), m.s)
	if err != nil {
		return nil, nil, err
	}
	vb, err := m.b.Zeros(bufShape, srcV.Dtype(), m.s)
	if err != nil {
		kb.Free()
		return nil, nil, err
	}
	from := n - offset
	if from <= 0 {
		return kb.(*mlx.Array), vb.(*mlx.Array), nil
	}
	stop := []int{shape[0], shape[1], from, shape[3]}
	wk, err := m.b.SliceUpdate(kb, srcK, []int{0, 0, 0, 0}, stop, m.s)
	if err != nil {
		kb.Free()
		vb.Free()
		return nil, nil, err
	}
	wv, err := m.b.SliceUpdate(vb, srcV, []int{0, 0, 0, 0}, stop, m.s)
	if err != nil {
		wk.Free()
		kb.Free()
		vb.Free()
		return nil, nil, err
	}
	kb.Free()
	vb.Free()
	if err := wk.Eval(); err != nil {
		wk.Free()
		wv.Free()
		return nil, nil, err
	}
	if err := wv.Eval(); err != nil {
		wk.Free()
		wv.Free()
		return nil, nil, err
	}
	return wk.(*mlx.Array), wv.(*mlx.Array), nil
}

// traceInputs allocates the trace's placeholder inputs: zero ids and pos,
// then a zero array of the same shape and dtype as every real slot.
func (m *Model) traceInputs() ([]*mlx.Array, error) {
	ids, err := m.b.NewArrayFromInt64([]int64{0}, []int{1, 1})
	if err != nil {
		return nil, err
	}
	pos, err := m.b.NewArrayFromInt32([]int32{0}, []int{1})
	if err != nil {
		ids.Free()
		return nil, err
	}
	out := []*mlx.Array{ids.(*mlx.Array), pos.(*mlx.Array)}
	for _, s := range m.cd.slots {
		for _, a := range s {
			z, err := m.b.Zeros(a.Shape(), a.Dtype(), m.s)
			if err != nil {
				freeMLX(out)
				return nil, err
			}
			out = append(out, z.(*mlx.Array))
		}
	}
	return out, nil
}

// ForwardDecodeCompiled runs one compiled step for the token at pos and
// returns the argmax next token as a [1,1] int64 array with AsyncEval
// already called.
func (m *Model) ForwardDecodeCompiled(tokenArr tensor.Array, pos int) (tensor.Array, error) {
	cd := m.cd
	if cd == nil || cd.closure == nil {
		return nil, fmt.Errorf("qwen4: compiled decode not prepared")
	}
	posArr, err := m.b.NewArrayFromInt32([]int32{int32(pos)}, []int{1})
	if err != nil {
		return nil, fmt.Errorf("qwen4: compiled decode: pos array: %w", err)
	}
	defer posArr.Free()

	inputs := make([]*mlx.Array, 0, 2+2*len(cd.slots))
	inputs = append(inputs, tokenArr.(*mlx.Array), posArr.(*mlx.Array))
	for _, s := range cd.slots {
		inputs = append(inputs, s[0], s[1])
	}
	outs, err := cd.closure.Apply(inputs)
	if err != nil {
		return nil, fmt.Errorf("qwen4: compiled decode apply: %w", err)
	}
	want := 2*len(cd.slots) + 1
	if len(outs) != want {
		freeMLX(outs)
		return nil, fmt.Errorf("qwen4: compiled decode: got %d outputs, want %d", len(outs), want)
	}
	// The outputs are lazy and the next step reads them as inputs, so
	// materialize them before the write-back frees what they replace.
	if err := mlx.AsyncEvalBatch(outs); err != nil {
		freeMLX(outs)
		return nil, fmt.Errorf("qwen4: compiled decode eval: %w", err)
	}
	idx := 0
	for i := range cd.slots {
		cd.slots[i][0].Free()
		cd.slots[i][1].Free()
		cd.slots[i][0] = outs[idx]
		cd.slots[i][1] = outs[idx+1]
		idx += 2
	}
	logits := outs[idx]

	idxArr, err := m.b.ArgMax(logits, false, m.s)
	logits.Free()
	if err != nil {
		return nil, fmt.Errorf("qwen4: compiled decode argmax: %w", err)
	}
	idx64, err := m.b.AsType(idxArr, tensor.Int64, m.s)
	idxArr.Free()
	if err != nil {
		return nil, fmt.Errorf("qwen4: compiled decode argmax cast: %w", err)
	}
	next, err := m.b.Reshape(idx64, []int{1, 1}, m.s)
	idx64.Free()
	if err != nil {
		return nil, fmt.Errorf("qwen4: compiled decode argmax reshape: %w", err)
	}
	if err := next.AsyncEval(); err != nil {
		next.Free()
		return nil, fmt.Errorf("qwen4: compiled decode async eval: %w", err)
	}
	return next, nil
}

// ReleaseCompiledDecode frees the closure and its state.
func (m *Model) ReleaseCompiledDecode() {
	if m.cd == nil {
		return
	}
	m.cd.free()
	m.cd = nil
}

// CompiledDecodeMaxPromptTokens caps the compiled step by the memory its
// fixed-shape buffers cost: 10 attention layers at 2 KB per token each.
const compiledDecodeMaxPromptTokens = 65536

func (m *Model) CompiledDecodeMaxPromptTokens() int { return compiledDecodeMaxPromptTokens }
