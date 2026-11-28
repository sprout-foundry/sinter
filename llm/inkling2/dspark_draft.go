//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"fmt"

	"github.com/sprout-foundry/sinter/tensor"
)

// draft proposes up to k tokens after anchor. anchor is the last committed
// token id and blockOffset its absolute position. It returns len-k ids.
//
// Row 0 of the block is the anchor's target input embedding; rows 1.. are
// the learned mask embedding. The block is bidirectional, so it always runs
// at the full trained width and the head reads rows 1..k.
func (d *dsparkHead) draft(anchor, blockOffset, k int, embed func(tensor.Array) (tensor.Array, error), baseProject func(tensor.Array) (tensor.Array, error), unpadded int) ([]int, error) {
	b, s := d.b, d.s
	if k <= 0 {
		return nil, nil
	}
	if k > d.maxDraft() {
		k = d.maxDraft()
	}
	o := &owner{}
	defer o.done()

	anchorArr, err := o.keep(b.NewArrayFromInt32([]int32{int32(anchor)}, []int{1, 1}))
	if err != nil {
		return nil, err
	}
	e0, err := o.keep(embed(anchorArr))
	if err != nil {
		return nil, err
	}
	e0, err = o.keep(b.Reshape(e0, []int{1, d.hidden}, s))
	if err != nil {
		return nil, err
	}
	e0, err = o.keep(b.AsType(e0, d.w.maskEmbed.Dtype(), s))
	if err != nil {
		return nil, err
	}
	maskRow, err := o.keep(b.Reshape(d.w.maskEmbed, []int{1, d.hidden}, s))
	if err != nil {
		return nil, err
	}
	rows := []tensor.Array{e0}
	for i := 0; i < d.cfg.BlockSize-1; i++ {
		rows = append(rows, maskRow)
	}
	x, err := o.keep(b.ConcatenateAxis(rows, 0, s))
	if err != nil {
		return nil, err
	}
	var residual tensor.Array
	for i := range d.w.layers {
		var next, nextRes tensor.Array
		next, nextRes, err = d.draftLayer(i, x, residual, blockOffset)
		if err != nil {
			return nil, fmt.Errorf("inkling2: dspark: draft layer %d: %w", i, err)
		}
		if residual != nil {
			residual.Free()
		}
		if i > 0 {
			x.Free()
		}
		x, residual = next, nextRes
	}
	o.own(residual)

	// Final norm over the fp32 sum of the last layer output and residual.
	xf, err := o.keep(b.AsType(x, tensor.Float32, s))
	if err != nil {
		return nil, err
	}
	rf, err := o.keep(b.AsType(residual, tensor.Float32, s))
	if err != nil {
		return nil, err
	}
	sum, err := o.keep(b.Add(xf, rf, s))
	if err != nil {
		return nil, err
	}
	final, err := o.keep(b.FastRMSNorm(sum, d.w.norm, d.eps, s))
	if err != nil {
		return nil, err
	}
	final, err = o.keep(b.AsType(final, x.Dtype(), s))
	if err != nil {
		return nil, err
	}
	head, err := o.keep(b.Slice(final, []int{1, 0}, []int{1 + k, d.hidden}, []int{1, 1}, s))
	if err != nil {
		return nil, err
	}

	// Base logits: the target's raw head over the draft rows, in bf16.
	baseT, err := o.keep(baseProject(head))
	if err != nil {
		return nil, err
	}
	base, err := o.keep(b.AsType(baseT, x.Dtype(), s))
	if err != nil {
		return nil, err
	}

	// Markov context per row: [head ‖ f_rnn] @ W_ctx.T + bias, in fp32.
	fWide, err := o.keep(b.RepeatAxis(d.fRnn, k, 0, s))
	if err != nil {
		return nil, err
	}
	ctxIn, err := o.keep(b.ConcatenateAxis([]tensor.Array{head, fWide}, 1, s))
	if err != nil {
		return nil, err
	}
	ctxF, err := o.keep(b.AsType(ctxIn, tensor.Float32, s))
	if err != nil {
		return nil, err
	}
	ctxM, err := o.keep(b.MatMul(ctxF, d.w.markov.ctxW.WT(), s))
	if err != nil {
		return nil, err
	}
	biasRow, err := o.keep(b.Reshape(d.w.markov.bias, []int{1, 3 * d.rank}, s))
	if err != nil {
		return nil, err
	}
	ctxM, err = o.keep(b.Add(ctxM, biasRow, s))
	if err != nil {
		return nil, err
	}

	// GRU over the drafted tokens: state' = g*state + (1-g)*cand;
	// logits_i = softcap(base_i + fold_b + fold @ latent_i).
	state, err := o.keep(b.Zeros([]int{1, d.rank}, x.Dtype(), s))
	if err != nil {
		return nil, err
	}
	foldT, err := o.keep(b.Transpose(d.w.markov.fold, s)) // [r, V]
	if err != nil {
		return nil, err
	}
	foldB, err := o.keep(b.Reshape(d.w.markov.foldB, []int{1, d.w.markov.foldB.Shape()[0]}, s))
	if err != nil {
		return nil, err
	}
	softcap := d.cap
	prev := anchor
	tokens := make([]int, 0, k)
	for i := 0; i < k; i++ {
		ctxRow, err := o.keep(b.Slice(ctxM, []int{i, 0}, []int{i + 1, 3 * d.rank}, []int{1, 1}, s))
		if err != nil {
			return nil, err
		}
		w1, err := o.keep(d.lookupW1(prev))
		if err != nil {
			return nil, err
		}
		inputs, err := o.keep(b.ConcatenateAxis([]tensor.Array{state, w1}, 1, s))
		if err != nil {
			return nil, err
		}
		inF, err := o.keep(b.AsType(inputs, tensor.Float32, s))
		if err != nil {
			return nil, err
		}
		rec, err := o.keep(b.MatMul(inF, d.w.markov.recW.WT(), s))
		if err != nil {
			return nil, err
		}
		rawF, err := o.keep(b.Add(rec, ctxRow, s))
		if err != nil {
			return nil, err
		}
		raw, err := o.keep(b.AsType(rawF, x.Dtype(), s))
		if err != nil {
			return nil, err
		}
		parts, err := b.SplitAxis(raw, []int{d.rank, 2 * d.rank}, 1, s)
		if err != nil {
			return nil, err
		}
		gate, cand, out := parts[0], parts[1], parts[2]
		o.own(gate)
		o.own(cand)
		o.own(out)
		gateF, err := o.keep(b.AsType(gate, tensor.Float32, s))
		if err != nil {
			return nil, err
		}
		gateF, err = o.keep(b.Sigmoid(gateF, s))
		if err != nil {
			return nil, err
		}
		candF, err := o.keep(b.AsType(cand, tensor.Float32, s))
		if err != nil {
			return nil, err
		}
		candF, err = o.keep(b.Tanh(candF, s))
		if err != nil {
			return nil, err
		}
		gB, err := o.keep(b.AsType(gateF, x.Dtype(), s))
		if err != nil {
			return nil, err
		}
		cB, err := o.keep(b.AsType(candF, x.Dtype(), s))
		if err != nil {
			return nil, err
		}
		keepState, err := o.keep(b.Multiply(gB, state, s))
		if err != nil {
			return nil, err
		}
		one, err := d.one(x.Dtype())
		if err != nil {
			return nil, err
		}
		oneMinusG, err := o.keep(b.Subtract(one, gB, s))
		if err != nil {
			return nil, err
		}
		newCand, err := o.keep(b.Multiply(oneMinusG, cB, s))
		if err != nil {
			return nil, err
		}
		state, err = o.keep(b.Add(keepState, newCand, s))
		if err != nil {
			return nil, err
		}
		outF, err := o.keep(b.AsType(out, tensor.Float32, s))
		if err != nil {
			return nil, err
		}
		outF, err = o.keep(b.Tanh(outF, s))
		if err != nil {
			return nil, err
		}
		latent, err := o.keep(b.AsType(outF, x.Dtype(), s))
		if err != nil {
			return nil, err
		}
		bias, err := o.keep(b.MatMul(latent, foldT, s)) // [1, V]
		if err != nil {
			return nil, err
		}
		bias, err = o.keep(b.Add(bias, foldB, s))
		if err != nil {
			return nil, err
		}
		baseRow, err := o.keep(b.Slice(base, []int{i, 0}, []int{i + 1, base.Shape()[1]}, []int{1, 1}, s))
		if err != nil {
			return nil, err
		}
		logits, err := o.keep(b.Add(baseRow, bias, s))
		if err != nil {
			return nil, err
		}
		logitsF, err := o.keep(b.AsType(logits, tensor.Float32, s))
		if err != nil {
			return nil, err
		}
		invCap, err := d.scalar(1 / softcap)
		if err != nil {
			return nil, err
		}
		logitsF, err = o.keep(b.Multiply(logitsF, invCap, s))
		if err != nil {
			return nil, err
		}
		logitsF, err = o.keep(b.Tanh(logitsF, s))
		if err != nil {
			return nil, err
		}
		capArr, err := d.scalar(softcap)
		if err != nil {
			return nil, err
		}
		logitsF, err = o.keep(b.Multiply(logitsF, capArr, s))
		if err != nil {
			return nil, err
		}
		if n := unpadded; n > 0 && n < logitsF.Shape()[1] {
			logitsF, err = o.keep(b.Slice(logitsF, []int{0, 0}, []int{1, n}, []int{1, 1}, s))
			if err != nil {
				return nil, err
			}
		}
		am, err := o.keep(b.ArgMax(logitsF, false, s))
		if err != nil {
			return nil, err
		}
		data, err := am.Uint32Data()
		if err != nil {
			return nil, err
		}
		if len(data) != 1 {
			return nil, fmt.Errorf("inkling2: dspark: argmax returned %d values", len(data))
		}
		prev = int(data[0])
		tokens = append(tokens, prev)
	}
	return tokens, nil
}

// lookupW1 gathers the Markov embedding of one token: [1, rank].
func (d *dsparkHead) lookupW1(tok int) (tensor.Array, error) {
	idx, err := d.b.NewScalarInt32(tok)
	if err != nil {
		return nil, err
	}
	defer idx.Free()
	row, err := d.b.GatherAxis(d.w.markov.w1, idx, 0, []int{1, d.rank}, d.s)
	if err != nil {
		return nil, err
	}
	defer row.Free()
	return d.b.Reshape(row, []int{1, d.rank}, d.s)
}
