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
	if len(in) != 2+4*slots {
		return nil, fmt.Errorf("inkling2: compiled body: got %d inputs, want %d", len(in), 2+4*slots)
	}

	st := &compiledState{
		pos:       tensor.Array(in[1]),
		kBufs:     make([]tensor.Array, slots),
		vBufs:     make([]tensor.Array, slots),
		kvConvs:   make([]tensor.Array, slots),
		postConvs: make([]tensor.Array, slots),
	}
	for slot := 0; slot < slots; slot++ {
		base := 2 + 4*slot
		st.kBufs[slot] = in[base]
		st.vBufs[slot] = in[base+1]
		st.kvConvs[slot] = in[base+2]
		st.postConvs[slot] = in[base+3]
	}

	if err := m.buildStepTables(st, st.kBufs[0].Shape()[2]); err != nil {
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

	logits, err := m.logitsFromHidden(h, blocks, 1)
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
	outs := make([]*mlx.Array, 0, 4*slots+1)
	retain := func(a tensor.Array) *mlx.Array {
		return m.b.RetainArray(a).(*mlx.Array)
	}
	for slot := 0; slot < slots; slot++ {
		outs = append(outs,
			retain(st.kBufs[slot]), retain(st.vBufs[slot]),
			retain(st.kvConvs[slot]), retain(st.postConvs[slot]))
	}
	outs = append(outs, retain(capped))
	return outs, nil
}

// compiledState is the per-slot cache state during one body run. Every slot
// is replaced as its layer visit runs.
type compiledState struct {
	kBufs     []tensor.Array
	vBufs     []tensor.Array
	kvConvs   []tensor.Array
	postConvs []tensor.Array
	pos       tensor.Array

	stepTables
}

// stepTables are the position-only tensors every layer visit reads. They
// depend on nothing but pos and the buffer capacity, so they are built once
// per step instead of once per visit; with 48 visits that is most of the
// small-op count of the step.
type stepTables struct {
	rowMask   tensor.Array // [1,1,cap,1] bool, true at pos
	fullBand  tensor.Array // [1,1,1,cap] additive causal mask
	localBand tensor.Array // [1,1,1,cap] causal mask cut to the window
	distIdx   tensor.Array // [1,1,1,cap] int32 relative-bias column per key
	distMask  tensor.Array // [1,1,1,cap] 1 where the distance is in range
}

func (t *stepTables) freeTables() {
	for _, a := range []tensor.Array{t.rowMask, t.fullBand, t.localBand, t.distIdx, t.distMask} {
		freeArr(a)
	}
}

func (m *Model) buildStepTables(st *compiledState, capacity int) error {
	var err error
	b, s := m.b, m.s
	posFlat, err := b.Reshape(st.pos, []int{1}, s)
	if err != nil {
		return err
	}
	defer posFlat.Free()
	rg, err := b.Arange(0, float64(capacity), 1, tensor.Int32, s)
	if err != nil {
		return err
	}
	defer rg.Free()

	eq, err := mlx.Equal(rg.(*mlx.Array), posFlat.(*mlx.Array), s.(*mlx.Stream))
	if err != nil {
		return err
	}
	st.rowMask, err = b.Reshape(eq, []int{1, 1, capacity, 1}, s)
	eq.Free()
	if err != nil {
		return err
	}

	if st.fullBand, err = m.paddedMask(capacity, st.pos, false); err != nil {
		return err
	}
	if st.localBand, err = m.paddedMask(capacity, st.pos, true); err != nil {
		return err
	}

	// Distance for key j is pos-j; out of [0, extent) it gathers column 0
	// and is zeroed by distMask.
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
	return err
}
