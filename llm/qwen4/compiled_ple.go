//go:build darwin && arm64 && cgo

package qwen4

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// compiledPLE runs pleLayer.forward for one token with its state as explicit
// inputs and outputs. windowIn is the [1, ngram-1] int64 array of the tokens
// before this one; ids is the [1,1] current token.
//
// hidden is [1, 1, hc*d]. Returns hidden + ple and the updated
// (window, conv rows).
func (m *Model) compiledPLE(hidden tensor.Array, p *pleLayer, th *tensorHash, ids, windowIn *mlx.Array, convIn *mlx.Array) (tensor.Array, []*mlx.Array, error) {
	b, s := m.b, m.s
	sm := s.(*mlx.Stream)
	three := []int{1, 1, 1}

	n := p.hash.ngram
	tok, err := b.ConcatenateAxis([]tensor.Array{tensor.Array(windowIn), tensor.Array(ids)}, 1, s)
	if err != nil {
		return nil, nil, err
	}
	defer tok.Free()

	// Next step's window drops the oldest token.
	windowNext, err := b.Slice(tok, []int{0, 1}, []int{1, n}, []int{1, 1}, s)
	if err != nil {
		return nil, nil, err
	}

	rowsArr, err := th.rows(tok.(*mlx.Array), sm)
	if err != nil {
		return nil, nil, fmt.Errorf("n-gram hash: %w", err)
	}
	defer rowsArr.Free()
	emb, err := p.compiledEmbedRows(rowsArr, b, s)
	if err != nil {
		return nil, nil, err
	}
	defer emb.Free()

	keyRaw, err := p.keyProj.Forward(emb, b, s)
	if err != nil {
		return nil, nil, fmt.Errorf("ple key_proj: %w", err)
	}
	defer keyRaw.Free()
	value, err := p.valueProj.Forward(emb, b, s)
	if err != nil {
		return nil, nil, fmt.Errorf("ple value_proj: %w", err)
	}
	defer value.Free()

	key, err := groupedRMSNorm(keyRaw, p.normKey, p.d, 1e-6, b, s)
	if err != nil {
		return nil, nil, err
	}
	defer key.Free()
	query, err := groupedRMSNorm(hidden, p.normQuery, p.d, 1e-6, b, s)
	if err != nil {
		return nil, nil, err
	}
	defer query.Free()

	streamShape := []int{1, 1, p.hc, p.d}
	keyS, err := b.Reshape(key, streamShape, s)
	if err != nil {
		return nil, nil, err
	}
	defer keyS.Free()
	queryS, err := b.Reshape(query, streamShape, s)
	if err != nil {
		return nil, nil, err
	}
	defer queryS.Free()
	dot, err := b.Multiply(keyS, queryS, s)
	if err != nil {
		return nil, nil, err
	}
	defer dot.Free()
	gate, err := b.Sum(dot, []int{3}, true, s)
	if err != nil {
		return nil, nil, err
	}
	gate, err = divScalar(b, s, gate, float32(math.Sqrt(float64(p.d))))
	if err != nil {
		return nil, nil, err
	}
	gateSig, err := sqrtSignSigmoid(gate, b, s)
	if err != nil {
		return nil, nil, err
	}
	defer gateSig.Free()

	valueS, err := b.Reshape(value, []int{1, 1, 1, p.d}, s)
	if err != nil {
		return nil, nil, err
	}
	defer valueS.Free()
	gatedS, err := b.Multiply(gateSig, valueS, s)
	if err != nil {
		return nil, nil, err
	}
	defer gatedS.Free()
	gated, err := b.Reshape(gatedS, []int{1, 1, p.convDim}, s)
	if err != nil {
		return nil, nil, err
	}
	defer gated.Free()

	normed, err := groupedRMSNorm(gated, p.normConv, p.d, 1e-6, b, s)
	if err != nil {
		return nil, nil, err
	}
	defer normed.Free()

	convInput, err := b.ConcatenateAxis([]tensor.Array{tensor.Array(convIn), normed}, 1, s)
	if err != nil {
		return nil, nil, err
	}
	defer convInput.Free()
	convOut, err := b.Conv1D(convInput, p.conv1d, 1, 0, n, p.convDim, s)
	if err != nil {
		return nil, nil, fmt.Errorf("ple conv1d: %w", err)
	}
	defer convOut.Free()
	convAct, err := llm.SiLU(convOut, b, s)
	if err != nil {
		return nil, nil, err
	}
	defer convAct.Free()

	convTail, err := b.Slice(convInput, []int{0, 1, 0}, []int{1, p.convStateLen + 1, p.convDim}, three, s)
	if err != nil {
		return nil, nil, err
	}
	convGated, err := b.Add(gated, convAct, s)
	if err != nil {
		convTail.Free()
		return nil, nil, err
	}
	defer convGated.Free()
	out, err := b.Add(hidden, convGated, s)
	if err != nil {
		convTail.Free()
		return nil, nil, err
	}
	return out, []*mlx.Array{windowNext.(*mlx.Array), convTail.(*mlx.Array)}, nil
}

// compiledEmbedRows gathers the tables at one token's rows, a [heads] int64
// array, into [1, 1, heads*headDim].
func (p *pleLayer) compiledEmbedRows(rows tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	parts := make([]tensor.Array, len(p.tables))
	for hd, table := range p.tables {
		idx1, err := b.Slice(rows, []int{hd}, []int{hd + 1}, []int{1}, s)
		if err != nil {
			freeAll(parts[:hd])
			return nil, err
		}
		idx, err := b.Reshape(idx1, []int{1, 1}, s)
		idx1.Free()
		if err != nil {
			freeAll(parts[:hd])
			return nil, err
		}
		emb, err := table.Lookup(idx, b, s)
		idx.Free()
		if err != nil {
			freeAll(parts[:hd])
			return nil, fmt.Errorf("ple table %d: %w", hd, err)
		}
		squeezed, err := b.SqueezeAxis(emb, 2, s)
		emb.Free()
		if err != nil {
			freeAll(parts[:hd])
			return nil, fmt.Errorf("ple table %d: %w", hd, err)
		}
		parts[hd] = squeezed
	}
	return b.ConcatenateAxis(parts, 2, s)
}
