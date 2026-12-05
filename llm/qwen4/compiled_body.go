//go:build darwin && arm64 && cgo

package qwen4

import (
	"fmt"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// compiledBody is the closure body: one decode step over all layers with
// every cache slot as explicit input and output. It runs once, as the
// trace; later steps replay the compiled graph. It must not read an array's
// data, which would bake the placeholder values into the graph.
//
//	in   = [ids [1,1] int64, pos [1] int32] + one pair per slot
//	out  = one pair per slot, then the logits [1, vocab]
func (m *Model) compiledBody(in []*mlx.Array) ([]*mlx.Array, error) {
	b, s := m.b, m.s
	out := make([]*mlx.Array, 0, len(in)-1)

	hyper, err := m.embed(tensor.Array(in[0]))
	if err != nil {
		return nil, err
	}
	defer freeArr(hyper)

	slot := 2
	for i := range m.w.layers {
		l := &m.w.layers[i]
		if l.ple != nil {
			next, upd, err := m.compiledPLE(hyper, l.ple, m.cd.hashes[m.pleIndex(i)], in[0], in[slot], in[slot+1])
			if err != nil {
				return nil, fmt.Errorf("layer %d ple: %w", i, err)
			}
			freeArr(hyper)
			hyper = next
			out = append(out, upd...)
			slot += 2
		}

		x, inj, err := l.attnHC.forward(hyper, b, s)
		if err != nil {
			return nil, fmt.Errorf("layer %d attention connection: %w", i, err)
		}
		var attn tensor.Array
		var upd []*mlx.Array
		if l.linearAttn != nil {
			attn, upd, err = m.compiledDelta(x, l.linearAttn, in[slot], in[slot+1])
		} else {
			attn, upd, err = m.compiledAttention(x, l.selfAttn, in[1], in[slot], in[slot+1], m.cd.cap)
		}
		x.Free()
		if err != nil {
			inj.Free()
			return nil, fmt.Errorf("layer %d attention: %w", i, err)
		}
		newHyper, err := inject(b, s, hyper, attn, inj, l.attnHC.hc)
		attn.Free()
		inj.Free()
		if err != nil {
			return nil, err
		}
		freeArr(hyper)
		hyper = newHyper
		out = append(out, upd...)
		slot += 2

		x, inj, err = l.mlpHC.forward(hyper, b, s)
		if err != nil {
			return nil, fmt.Errorf("layer %d mlp connection: %w", i, err)
		}
		mlpOut, err := l.moe.forward(x, b, s)
		x.Free()
		if err != nil {
			inj.Free()
			return nil, fmt.Errorf("layer %d moe: %w", i, err)
		}
		newHyper, err = inject(b, s, hyper, mlpOut, inj, l.mlpHC.hc)
		mlpOut.Free()
		inj.Free()
		if err != nil {
			return nil, err
		}
		freeArr(hyper)
		hyper = newHyper
	}

	logits, err := m.computeLogits(hyper)
	if err != nil {
		return nil, err
	}
	return append(out, logits.(*mlx.Array)), nil
}

// pleIndex maps a layer number to its position among the PLE layers.
func (m *Model) pleIndex(layer int) int {
	n := 0
	for i := 0; i < layer; i++ {
		if m.w.layers[i].ple != nil {
			n++
		}
	}
	return n
}
