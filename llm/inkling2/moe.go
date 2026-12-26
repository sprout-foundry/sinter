//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// blockAttention is the reference's depth attention: a softmax over the
// block axis, where the learned query scores each snapshot.
//
// blocks is [N, B, L, H] (N may be 0) and h is [B, L, H]. query is [H] or
// [nQueries, H]. Returns [B, L, H] for one query, or [B, L, nQueries*H] for
// several.
//
// The softmax runs over the block axis, so each position independently mixes
// the snapshots. That is why this is not an SDPA call: the "keys" are the
// snapshots themselves, not a per-position cache.
//
// One Metal kernel does the whole thing where the backend allows; the
// multi-op expansion below is the fallback and the parity reference.
func (m *Model) blockAttention(query, blocks, h tensor.Array) (tensor.Array, error) {
	if out, err := m.fusedBlockAttention(query, blocks, h); err == nil {
		return out, nil
	}
	return m.blockAttentionOps(query, blocks, h)
}

func (m *Model) blockAttentionOps(query, blocks, h tensor.Array) (tensor.Array, error) {
	shape := h.Shape()
	seqLen := shape[1]
	hidden := shape[len(shape)-1]

	qShape := query.Shape()
	nQueries := 1
	if len(qShape) == 2 {
		nQueries = qShape[0]
	}
	q, err := m.b.Reshape(query, []int{nQueries, hidden}, m.s)
	if err != nil {
		return nil, fmt.Errorf("block query reshape: %w", err)
	}
	defer q.Free()

	// Append h as the last block: [N, B, L, H] -> [N+1, B, L, H].
	exp, err := m.b.Reshape(h, []int{1, shape[0], seqLen, hidden}, m.s)
	if err != nil {
		return nil, fmt.Errorf("block state reshape: %w", err)
	}
	defer exp.Free()

	stacked, err := m.b.ConcatenateAxis([]tensor.Array{blocks, exp}, 0, m.s)
	if err != nil {
		return nil, fmt.Errorf("block concat: %w", err)
	}
	defer stacked.Free()

	// [N, B, L, H] -> [B, L, N, H] so the block axis sits before hidden.
	stacked, err = m.b.TransposeAxes(stacked, []int{1, 2, 0, 3}, m.s)
	if err != nil {
		return nil, fmt.Errorf("block transpose: %w", err)
	}
	defer stacked.Free()

	// scores = stacked @ q^T * scale, [B, L, N, nQueries].
	qT, err := m.b.TransposeAxes(q, []int{1, 0}, m.s)
	if err != nil {
		return nil, fmt.Errorf("block query transpose: %w", err)
	}
	defer qT.Free()

	scores, err := m.b.MatMul(stacked, qT, m.s)
	if err != nil {
		return nil, fmt.Errorf("block scores: %w", err)
	}
	defer scores.Free()

	scale := float32(1.0 / math.Sqrt(float64(hidden)))
	scores, err = m.b.Multiply(scores, m.o.scalar(scale), m.s)
	if err != nil {
		return nil, fmt.Errorf("block scale: %w", err)
	}
	defer scores.Free()

	weights, err := m.b.SoftmaxAxis(scores, 2, m.s)
	if err != nil {
		return nil, fmt.Errorf("block softmax: %w", err)
	}
	defer weights.Free()

	// weights^T @ stacked: [B, L, nQueries, N] @ [B, L, N, H].
	wT, err := m.b.TransposeAxes(weights, []int{0, 1, 3, 2}, m.s)
	if err != nil {
		return nil, fmt.Errorf("block weights transpose: %w", err)
	}
	defer wT.Free()

	out, err := m.b.MatMul(wT, stacked, m.s)
	if err != nil {
		return nil, fmt.Errorf("block mix: %w", err)
	}
	defer out.Free()

	if nQueries == 1 {
		return m.b.Reshape(out, []int{shape[0], seqLen, hidden}, m.s)
	}
	return m.b.Reshape(out, []int{shape[0], seqLen, nQueries * hidden}, m.s)
}

// applyMessageGate mixes a hidden state with a message slot:
// (1 - tanh(forget)) * x + tanh(message) * message.
//
// messages is [B, L, 4, H]; slot selects which of q/k/v/mlp to read. When
// gate is nil the caller already applied the gate and only the message
// branch matters, so the result is the message term alone.
func (m *Model) applyMessageGate(gate *messageGateWeights, x, messages tensor.Array, slot int) (tensor.Array, error) {
	o := m.o
	shape := x.Shape()

	// [B, L, 4, H] -> [B, L, H] for the requested slot.
	msg, err := m.b.Slice(messages, []int{0, 0, slot, 0},
		[]int{shape[0], shape[1], slot + 1, shape[len(shape)-1]}, []int{1, 1, 1, 1}, m.s)
	if err != nil {
		return nil, fmt.Errorf("message slot: %w", err)
	}
	defer msg.Free()
	msg, err = m.b.Reshape(msg, []int{shape[0], shape[1], shape[len(shape)-1]}, m.s)
	if err != nil {
		return nil, fmt.Errorf("message reshape: %w", err)
	}
	defer msg.Free()

	if gate == nil {
		return m.b.RetainArray(msg), nil
	}
	if shape[1] > 1 {
		// A slot of several rows is strided; the kernels read packed rows.
		packed, perr := m.o.packed(msg)
		if perr != nil {
			return nil, perr
		}
		defer packed.Free()
		msg = packed
	}

	if out, ferr := m.fusedMessageGate(gate, x, msg, float32(m.cfg.RMSNormEPS)); ferr == nil {
		return out, nil
	}
	if shape[0] == 1 && shape[1] >= 1 && shape[1] <= 8 && x.Dtype() == msg.Dtype() {
		// Up to a few packed rows: one kernel normalizes x and the message
		// into the down projection's input, and one applies the gate mix
		// after the up projection. Longer or strided sequences take the
		// op-by-op path below.
		cat, kerr := m.messageNorm(x, msg, float32(m.cfg.RMSNormEPS))
		if kerr == nil {
			out, gerr := m.messageGateForward(gate, cat, x, msg)
			cat.Free()
			return out, gerr
		}
	}

	// Both inputs are normalized over their own hidden axis, so stacking
	// them as [B, L, 2, H] lets one norm serve both; the result is already
	// the down projection's [B, L, 2H] input once flattened.
	hidden := shape[len(shape)-1]
	x4, err := m.b.Reshape(x, []int{shape[0], shape[1], 1, hidden}, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate x reshape: %w", err)
	}
	defer x4.Free()
	m4, err := m.b.Reshape(msg, []int{shape[0], shape[1], 1, hidden}, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate msg reshape: %w", err)
	}
	defer m4.Free()
	stacked, err := m.b.ConcatenateAxis([]tensor.Array{x4, m4}, 2, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate stack: %w", err)
	}
	defer stacked.Free()
	normed, err := o.unweightedRMSNorm(stacked, float32(m.cfg.RMSNormEPS), nil)
	if err != nil {
		return nil, fmt.Errorf("gate norm: %w", err)
	}
	defer normed.Free()
	cat, err := m.b.Reshape(normed, []int{shape[0], shape[1], 2 * hidden}, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate flatten: %w", err)
	}
	defer cat.Free()

	rank, err := gate.down.Forward(cat, m.b, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate down_proj: %w", err)
	}
	defer rank.Free()

	// forget and message gates in one matmul: [B, L, 2H], forget first.
	both, err := gate.up.Forward(rank, m.b, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate up projections: %w", err)
	}
	defer both.Free()
	both, err = m.b.Tanh(both, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate tanh: %w", err)
	}
	defer both.Free()
	forget, err := m.b.Slice(both, []int{0, 0, 0}, []int{shape[0], shape[1], hidden}, []int{1, 1, 1}, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate forget split: %w", err)
	}
	defer forget.Free()
	msgGate, err := m.b.Slice(both, []int{0, 0, hidden}, []int{shape[0], shape[1], 2 * hidden}, []int{1, 1, 1}, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate message split: %w", err)
	}
	defer msgGate.Free()

	// (1 - forget) * x
	oneMinus, err := m.b.Subtract(o.scalar(1), forget, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate one-minus: %w", err)
	}
	defer oneMinus.Free()

	keep, err := m.b.Multiply(x, oneMinus, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate keep: %w", err)
	}
	defer keep.Free()

	// message_gate * message
	add, err := m.b.Multiply(msgGate, msg, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate message: %w", err)
	}
	defer add.Free()

	out, err := m.b.Add(keep, add, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate combine: %w", err)
	}
	return out, nil
}

// messageInput builds the [B, L, 4, H] messages a loop layer reads from the
// previous pass: one learned query per slot attends over that pass's block
// snapshots plus its final hidden state, which normH holds already
// normalized (the snapshots are stored normalized).
func (m *Model) messageInput(prevBlocks, normH tensor.Array, loopIdx int) (tensor.Array, error) {
	shape := normH.Shape()
	seqLen := shape[1]
	hidden := shape[len(shape)-1]

	// Queries for this layer: [4, H].
	q, err := m.b.Slice(m.w.messageInputQuery, []int{loopIdx, 0, 0},
		[]int{loopIdx + 1, 4, hidden}, []int{1, 1, 1}, m.s)
	if err != nil {
		return nil, fmt.Errorf("message query slice: %w", err)
	}
	defer q.Free()
	q, err = m.b.Reshape(q, []int{4, hidden}, m.s)
	if err != nil {
		return nil, fmt.Errorf("message query reshape: %w", err)
	}
	defer q.Free()

	out, err := m.blockAttention(q, prevBlocks, normH)
	if err != nil {
		return nil, fmt.Errorf("message attention: %w", err)
	}
	defer out.Free()

	return m.b.Reshape(out, []int{shape[0], seqLen, 4, hidden}, m.s)
}

// moe runs the sparse mixture-of-experts block.
func (m *Model) moe(mw *moeWeights, x tensor.Array) (tensor.Array, error) {
	cfg := m.cfg
	shape := x.Shape()
	seqLen := shape[1]
	hidden := shape[len(shape)-1]

	flat, err := m.b.Reshape(x, []int{seqLen, hidden}, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe reshape: %w", err)
	}
	defer flat.Free()

	k := cfg.NumExpertsPerTok
	idx, normed, err := m.moeRoute(mw, flat)
	if err != nil {
		return nil, err
	}
	defer idx.Free()
	defer normed.Free()

	if seqLen*k >= sortedMoEMinPairs {
		return m.moeSorted(mw, flat, idx, normed, shape)
	}

	if seqLen > 1 && m.fusedExpertFits(mw.gateUp) && m.fusedExpertFits(mw.down) {
		return m.moePairs(mw, flat, idx, normed, shape, k)
	}

	down, err := m.moeExperts(mw, flat, idx)
	if err != nil {
		return nil, err
	}
	defer down.Free()

	// down is [L, k, 1, H]; weight by the router scores and sum over k.
	w4, err := m.b.Reshape(normed, []int{seqLen, k, 1, 1}, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe weight reshape: %w", err)
	}
	defer w4.Free()

	weighted, err := m.b.Multiply(down, w4, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe weight apply: %w", err)
	}
	defer weighted.Free()

	summed, err := m.b.Sum(weighted, []int{1, 2}, false, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe sum: %w", err)
	}
	defer summed.Free()

	return m.b.Reshape(summed, []int{shape[0], seqLen, hidden}, m.s)
}

// moeRoute picks each token's experts: flat is [L, H]; idx and normed (the
// routing weights) are [L, k].
func (m *Model) moeRoute(mw *moeWeights, flat tensor.Array) (idx, normed tensor.Array, err error) {
	return m.moeRouteLogits(mw, flat, nil)
}

// moeRouteLogits is moeRoute with the router logits already computed, when
// given.
func (m *Model) moeRouteLogits(mw *moeWeights, flat, given tensor.Array) (idx, normed tensor.Array, err error) {
	// Router logits: [L, numExperts]. One kernel for the single-token step.
	var logits tensor.Array
	if given != nil {
		logits = m.b.RetainArray(given)
	}
	if w := mw.gate.W(); logits == nil && w != nil && flat.Dtype() == tensor.Float32 && flat.Size() == flat.Shape()[len(flat.Shape())-1] {
		logits = m.fusedMatVec(w, flat, []int{flat.Shape()[0], w.Shape()[0]})
	}
	if logits == nil {
		if logits, err = mw.gate.Forward(flat, m.b, m.s); err != nil {
			return nil, nil, fmt.Errorf("moe gate: %w", err)
		}
	}
	defer logits.Free()

	// scores = sigmoid(logits); selection uses scores + correction bias.
	// One kernel where the backend allows, else the op-by-op form.
	return m.routeExperts(logits, mw.gateBias, m.cfg.NumExpertsPerTok, float32(m.cfg.RouteScale))
}

// moeExperts runs each token's selected experts through gather_qmm, [L, 1,
// 1, H] x [E, out, in]: flat is [L, H], idx [L, k]. The result is [L, k, 1,
// H], one row per expert, not yet weighted.
func (m *Model) moeExperts(mw *moeWeights, flat, idx tensor.Array) (tensor.Array, error) {
	shape := flat.Shape()
	x3, err := m.b.Reshape(flat, []int{shape[0], 1, 1, shape[1]}, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe x reshape: %w", err)
	}
	defer x3.Free()
	return m.expertMLP(mw, x3, idx, false)
}

// moeOneToken is moe for a [1, 1, H] token with the experts left unsummed:
// down [1, k, 1, H] and the routing weights [1, k], for a consumer that
// folds the weighted sum into its own kernel. logits, when given, are the
// token's router logits.
func (m *Model) moeOneToken(mw *moeWeights, x, logits tensor.Array) (down, weights tensor.Array, err error) {
	shape := x.Shape()
	flat, err := m.b.Reshape(x, []int{1, shape[len(shape)-1]}, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe reshape: %w", err)
	}
	defer flat.Free()
	idx, weights, err := m.moeRouteLogits(mw, flat, logits)
	if err != nil {
		return nil, nil, err
	}
	defer idx.Free()
	if down, err = m.moeExperts(mw, flat, idx); err != nil {
		weights.Free()
		return nil, nil, err
	}
	return down, weights, nil
}

// expertMix is the convStepMix that follows a one-token down projection:
// the routing weights mixW [1, P], the post-MLP conv weight [N, kernel, 1]
// and state [1, kernel-1, N], the residual [1, 1, N] or nil, and the
// output dtype.
type expertMix struct {
	mixW, convWeight, state, res tensor.Array
	kernel                       int
	dtype                        tensor.Dtype
}

// moeOneTokenMix is moeOneToken followed by convStepMix with mix's conv,
// the weighted sum running inside the down projection's kernel. It returns
// the conv's output and next state, or an error when the experts do not
// take the fused kernels; mix.mixW is filled in here.
func (m *Model) moeOneTokenMix(mw *moeWeights, x, logits tensor.Array, mix expertMix) (out, next tensor.Array, err error) {
	if noFusedExpert || mw.down.mode != mw.gateUp.mode || !(mw.down.mode == "nvfp4" && mw.down.globalSc != nil || mw.down.mode == "mxfp8" && mw.down.globalSc == nil) {
		return nil, nil, fmt.Errorf("inkling2: experts do not take the fused down mix")
	}
	shape := x.Shape()
	flat, err := m.b.Reshape(x, []int{1, shape[len(shape)-1]}, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe reshape: %w", err)
	}
	defer flat.Free()
	idx, weights, err := m.moeRouteLogits(mw, flat, logits)
	if err != nil {
		return nil, nil, err
	}
	defer idx.Free()
	defer weights.Free()
	act := m.fusedGatherExpertSwiglu(flat, mw.gateUp, idx)
	if act == nil {
		return nil, nil, fmt.Errorf("inkling2: gate_up does not take the fused kernel")
	}
	defer act.Free()
	p := idx.Size()
	e := mw.down
	rows, err := m.b.Reshape(act, []int{p, act.Size() / p}, m.s)
	if err != nil {
		return nil, nil, err
	}
	defer rows.Free()
	pairs, err := m.b.Reshape(idx, []int{p}, m.s)
	if err != nil {
		return nil, nil, err
	}
	defer pairs.Free()
	mix.mixW = weights
	out, next = m.nvfp4GatherMatVecWith(rows, e.packed, e.scales, e.globalSc, pairs, e.groupSize, e.bits, e.mode, nil, &mix)
	if out == nil {
		return nil, nil, fmt.Errorf("inkling2: down does not take the fused mix kernel")
	}
	return out, next, nil
}

// fusedExpertFits reports whether gatherExpert would run the expert
// through the fused NVFP4 matvec, given the expert's weights alone.
func (m *Model) fusedExpertFits(e *expertWeight) bool {
	return !noFusedExpert && e.mode == "nvfp4" && e.bits == 4 && e.groupSize == 16 && e.globalSc != nil
}

// moePairs is the experts half of moe for a few tokens with fused-kernel
// experts: every (token, expert) pair becomes its own row, the token's
// hidden state repeated, in the token-major order of idx, so the one-token
// matvec runs all pairs in one launch. x is flat [L, H], idx and normed
// are [L, k].
func (m *Model) moePairs(mw *moeWeights, flat, idx, normed tensor.Array, shape []int, k int) (tensor.Array, error) {
	seqLen := shape[1]
	hidden := shape[len(shape)-1]

	// Each token's row repeats k times through a broadcast add.
	xr, err := m.b.Reshape(flat, []int{seqLen, 1, 1, 1, hidden}, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe x repeat reshape: %w", err)
	}
	defer xr.Free()
	reps, err := m.b.Zeros([]int{seqLen, k, 1, 1, hidden}, flat.Dtype(), m.s)
	if err != nil {
		return nil, fmt.Errorf("moe x repeat: %w", err)
	}
	defer reps.Free()
	xp, err := m.b.Add(xr, reps, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe x repeat add: %w", err)
	}
	defer xp.Free()
	x3, err := m.b.Reshape(xp, []int{seqLen * k, 1, 1, hidden}, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe x pairs reshape: %w", err)
	}
	defer x3.Free()
	idxP, err := m.b.Reshape(idx, []int{1, seqLen * k}, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe idx pairs reshape: %w", err)
	}
	defer idxP.Free()

	down, err := m.expertMLP(mw, x3, idxP, false)
	if err != nil {
		return nil, err
	}
	defer down.Free()

	// down is [L*k, 1, 1, H]; weight by the router scores and sum over k.
	d5, err := m.b.Reshape(down, []int{seqLen, k, 1, 1, hidden}, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe down reshape: %w", err)
	}
	defer d5.Free()
	w4, err := m.b.Reshape(normed, []int{seqLen, k, 1, 1, 1}, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe weight reshape: %w", err)
	}
	defer w4.Free()

	weighted, err := m.b.Multiply(d5, w4, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe weight apply: %w", err)
	}
	defer weighted.Free()

	summed, err := m.b.Sum(weighted, []int{1, 2}, false, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe sum: %w", err)
	}
	defer summed.Free()

	return m.b.Reshape(summed, []int{shape[0], seqLen, hidden}, m.s)
}

// routeExperts selects each token's experts and routing weights: the
// sigmoid scores, the selection bias, top-k, then normalization and the
// route scale. It returns the [L, k] expert ids and their weights.
func (m *Model) routeExperts(logits, gateBias tensor.Array, k int, routeScale float32) (tensor.Array, tensor.Array, error) {
	idx, weights, err := m.fusedExpertRouting(logits, gateBias, k, routeScale)
	if err == nil {
		return idx, weights, nil
	}
	return m.routeOps(logits, gateBias, k, routeScale)
}

// routeOps is the router as separate ops, the parity reference for the
// fused kernel and the path on backends without it.
func (m *Model) routeOps(logits, gateBias tensor.Array, k int, routeScale float32) (tensor.Array, tensor.Array, error) {
	scores, err := m.b.Sigmoid(logits, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe scores: %w", err)
	}
	defer scores.Free()

	biased, err := m.b.Add(scores, gateBias, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe bias: %w", err)
	}
	defer biased.Free()

	// The reference partitions -biased at k-1 and takes the first k. Its
	// tie-breaking is part of the routing, so keep the exact form.
	neg, err := m.b.Negative(biased, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe negate: %w", err)
	}
	defer neg.Free()

	partitioned, err := m.b.ArgPartitionAxis(neg, k-1, -1, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe topk: %w", err)
	}
	defer partitioned.Free()

	shape := logits.Shape()
	idx, err := m.b.Slice(partitioned, []int{0, 0}, []int{shape[0], k}, []int{1, 1}, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe topk slice: %w", err)
	}
	defer idx.Free()

	weights, err := m.b.TakeAlongAxis(scores, idx, 1, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe weight gather: %w", err)
	}
	defer weights.Free()

	wsum, err := m.b.Sum(weights, []int{-1}, true, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe weight sum: %w", err)
	}
	defer wsum.Free()

	normed, err := m.b.Divide(weights, wsum, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe weight norm: %w", err)
	}
	defer normed.Free()

	normed, err = m.b.Multiply(normed, m.o.scalar(routeScale), m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe weight scale: %w", err)
	}
	return m.b.RetainArray(idx), normed, nil
}

// sortedMoEMinPairs is the (token, expert) pair count from which the experts
// run sorted. Unsorted, gather_qmm does one matvec per pair and re-reads the
// expert's weights each time; sorted by expert, MLX batches each expert's
// pairs into one matmul that reads its weights once.
const sortedMoEMinPairs = 64

// moeSorted is the experts half of moe for many tokens: it sorts the
// flattened (token, expert) pairs by expert, runs both expert matmuls in that
// order, and restores token order once at the end.
func (m *Model) moeSorted(mw *moeWeights, flat, idx, normed tensor.Array, shape []int) (tensor.Array, error) {
	b, s := m.b, m.s
	seqLen, hidden := shape[1], shape[len(shape)-1]
	k := m.cfg.NumExpertsPerTok
	n := seqLen * k

	pairs, err := b.Reshape(idx, []int{n}, s)
	if err != nil {
		return nil, fmt.Errorf("moe pairs: %w", err)
	}
	defer pairs.Free()
	order, err := argsort(pairs, s)
	if err != nil {
		return nil, fmt.Errorf("moe sort: %w", err)
	}
	defer order.Free()
	experts, err := b.TakeAlongAxis(pairs, order, 0, s)
	if err != nil {
		return nil, fmt.Errorf("moe sorted experts: %w", err)
	}
	defer experts.Free()

	// Pair p belongs to token p / k.
	orderF, err := b.AsType(order, tensor.Float32, s)
	if err != nil {
		return nil, err
	}
	defer orderF.Free()
	tokF, err := b.Divide(orderF, m.o.scalar(float32(k)), s)
	if err != nil {
		return nil, err
	}
	defer tokF.Free()
	tok, err := b.AsType(tokF, tensor.Int32, s)
	if err != nil {
		return nil, err
	}
	defer tok.Free()
	src := flat
	if flat.Dtype() != sortedExpertDtype {
		if src, err = b.AsType(flat, sortedExpertDtype, s); err != nil {
			return nil, err
		}
		defer src.Free()
	}
	// Weight each pair by its router score, then put the pairs back in
	// token order and sum each token's k experts.
	weights, err := b.Reshape(normed, []int{n}, s)
	if err != nil {
		return nil, err
	}
	defer weights.Free()
	weights, err = b.TakeAlongAxis(weights, order, 0, s)
	if err != nil {
		return nil, fmt.Errorf("moe sorted weights: %w", err)
	}
	defer weights.Free()
	unsorted, err := m.sortedExpertMLP(mw, src, tok, experts, weights, order, n, hidden)
	if err != nil {
		return nil, err
	}
	defer unsorted.Free()
	perToken, err := b.Reshape(unsorted, []int{seqLen, k, hidden}, s)
	if err != nil {
		return nil, err
	}
	defer perToken.Free()
	summed, err := b.Sum(perToken, []int{1}, false, s)
	if err != nil {
		return nil, fmt.Errorf("moe sum: %w", err)
	}
	defer summed.Free()
	return b.Reshape(summed, []int{shape[0], seqLen, hidden}, s)
}

// sortedExpertMLP runs the experts over the n pairs sorted by expert and
// scales each output row by its router weight. Sorted pair i is pair
// order[i], of token row tok[i] of src; the result [n, hidden] is back in
// pair order.
func (m *Model) sortedExpertMLP(mw *moeWeights, src, tok, experts, weights, order tensor.Array, n, hidden int) (tensor.Array, error) {
	b, s := m.b, m.s
	if m.b.Name() == "metal" && sortedGemmFits(mw.gateUp) && sortedGemmFits(mw.down) {
		tiles, maxTiles, err := m.sortedExpertTiles(experts, m.cfg.NRoutedExperts)
		if err != nil {
			return nil, err
		}
		defer tiles.Free()
		act, err := m.sortedExpertMatMul(src, tok, n, mw.gateUp, tiles, maxTiles, sortedGemmSwiglu, nil, nil)
		if err != nil {
			return nil, fmt.Errorf("moe gate_up: %w", err)
		}
		defer act.Free()
		out, err := m.sortedExpertMatMul(act, nil, n, mw.down, tiles, maxTiles, sortedGemmWeighted, weights, order)
		if err != nil {
			return nil, fmt.Errorf("moe down: %w", err)
		}
		return out, nil
	}

	rows, err := m.takeRows(src, tok, n, hidden)
	if err != nil {
		return nil, fmt.Errorf("moe gather tokens: %w", err)
	}
	defer rows.Free()
	x3, err := b.Reshape(rows, []int{n, 1, hidden}, s)
	if err != nil {
		return nil, err
	}
	defer x3.Free()
	down, err := m.expertMLP(mw, x3, experts, true)
	if err != nil {
		return nil, err
	}
	defer down.Free()
	w2, err := b.Reshape(weights, []int{n, 1}, s)
	if err != nil {
		return nil, err
	}
	defer w2.Free()
	down2, err := b.Reshape(down, []int{n, hidden}, s)
	if err != nil {
		return nil, err
	}
	defer down2.Free()
	weighted, err := b.Multiply(down2, w2, s)
	if err != nil {
		return nil, fmt.Errorf("moe weight apply: %w", err)
	}
	defer weighted.Free()
	inv, err := argsort(order, s)
	if err != nil {
		return nil, fmt.Errorf("moe unsort: %w", err)
	}
	defer inv.Free()
	unsorted, err := m.takeRows(weighted, inv, n, hidden)
	if err != nil {
		return nil, fmt.Errorf("moe unsort rows: %w", err)
	}
	return unsorted, nil
}

// sortedExpertDtype is the activation dtype of the sorted expert matmuls.
// gather_qmm runs fp16 about 13% faster than fp32 and accumulates in fp32;
// the expert inputs are RMS-normalized and their outputs are small, well
// inside fp16's range.
var sortedExpertDtype = tensor.Float16

// argsort returns the indices that sort a 1-D array ascending.
func argsort(a tensor.Array, s tensor.Stream) (tensor.Array, error) {
	return mlx.ArgSortAxis(a.(*mlx.Array), 0, s.(*mlx.Stream))
}

// takeRows gathers rows of a [rows, width] matrix: out[i] = x[at[i]].
func (m *Model) takeRows(x, at tensor.Array, n, width int) (tensor.Array, error) {
	at2, err := m.b.Reshape(at, []int{n, 1}, m.s)
	if err != nil {
		return nil, err
	}
	defer at2.Free()
	return m.b.TakeAlongAxis(x, at2, 0, m.s)
}

// expertMLP runs the selected experts' gate_up, softcapped SwiGLU and down
// projections. x is [..., 1, H] and broadcasts against idx; sorted says idx
// is in ascending expert order.
func (m *Model) expertMLP(mw *moeWeights, x, idx tensor.Array, sorted bool) (tensor.Array, error) {
	if act := m.fusedGatherExpertSwiglu(x, mw.gateUp, idx); act != nil {
		defer act.Free()
		down, err := m.gatherExpert(act, mw.down, idx, sorted)
		if err != nil {
			return nil, fmt.Errorf("moe down: %w", err)
		}
		return down, nil
	}
	gateUp, err := m.gatherExpert(x, mw.gateUp, idx, sorted)
	if err != nil {
		return nil, fmt.Errorf("moe gate_up: %w", err)
	}
	defer gateUp.Free()

	// The kernel takes the interleaved gate_up output directly. It returns
	// [..., inter]; the op path returns [..., inter, 1], which the reshape
	// below drops, so flatten both to [..., inter] here.
	inter := m.cfg.IntermediateSize
	var act tensor.Array
	if act, err = m.fusedSwiglu(gateUp, float32(m.cfg.MLPGateSoftcap), float32(m.cfg.MLPUpSoftcap)); err != nil {
		act, err = m.expertMLPOps(gateUp, inter)
	}
	if err != nil {
		return nil, fmt.Errorf("moe swiglu: %w", err)
	}
	defer act.Free()

	// Drop the length-1 axis the split left behind: [..., inter, 1] -> [..., inter].
	actShape := act.Shape()
	if n := len(actShape); actShape[n-1] == 1 && n >= 2 && actShape[n-2] == inter {
		act2, err := m.b.Reshape(act, actShape[:n-1], m.s)
		if err != nil {
			return nil, fmt.Errorf("moe act reshape: %w", err)
		}
		act.Free()
		act = act2
	}

	down, err := m.gatherExpert(act, mw.down, idx, sorted)
	if err != nil {
		return nil, fmt.Errorf("moe down: %w", err)
	}
	return down, nil
}

// expertMLPOps is the SwiGLU as separate ops: split the interleaved gate_up
// output into gate and up, then softcap each. Returns [..., inter, 1].
func (m *Model) expertMLPOps(gateUp tensor.Array, inter int) (tensor.Array, error) {
	guShape := gateUp.Shape()
	reshaped, err := m.b.Reshape(gateUp, append(append([]int{}, guShape[:len(guShape)-1]...), inter, 2), m.s)
	if err != nil {
		return nil, fmt.Errorf("moe gate_up reshape: %w", err)
	}
	defer reshaped.Free()

	rs := reshaped.Shape()
	parts, err := m.b.SplitAxis(reshaped, []int{1}, len(rs)-1, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe gate_up split: %w", err)
	}
	gatePart, upPart := parts[0], parts[1]
	defer gatePart.Free()
	defer upPart.Free()

	return m.softcappedSwiGLU(gatePart, upPart)
}

// gatherExpert dispatches each token to its selected experts. One token's
// NVFP4 or MXFP8 matvec goes through the fused kernel, which is faster than MLX's
// gather_qmv at these shapes; everything else is MLX.
func (m *Model) gatherExpert(x tensor.Array, e *expertWeight, idx tensor.Array, sorted bool) (tensor.Array, error) {
	if out := m.fusedGatherExpert(x, e, idx); out != nil {
		return out, nil
	}
	out, err := m.b.GatherQuantizedMatMul(x, e.packed, e.scales, nil, e.globalSc, nil, idx,
		true, e.groupSize, e.bits, e.mode, sorted, m.s)
	if err != nil {
		return nil, fmt.Errorf("gather_qmm: %w", err)
	}
	return out, nil
}

// fusedGatherExpert is the one-token fused path of gatherExpert, or nil
// when the inputs do not fit it. x is flattened to [xrows, K] with one row
// per pair or one row for all pairs, idx to [P].
func (m *Model) fusedGatherExpert(x tensor.Array, e *expertWeight, idx tensor.Array) tensor.Array {
	return m.fusedGatherExpertWith(x, e, idx, false)
}

// fusedGatherExpertSwiglu is fusedGatherExpert over the gate_up experts
// with the SwiGLU applied in the same kernel, or nil when it does not fit.
func (m *Model) fusedGatherExpertSwiglu(x tensor.Array, e *expertWeight, idx tensor.Array) tensor.Array {
	return m.fusedGatherExpertWith(x, e, idx, true)
}

func (m *Model) fusedGatherExpertWith(x tensor.Array, e *expertWeight, idx tensor.Array, swiglu bool) tensor.Array {
	if noFusedExpert || !(e.mode == "nvfp4" && e.globalSc != nil || e.mode == "mxfp8" && e.globalSc == nil) {
		return nil
	}
	K := e.packed.Shape()[2] * 32 / e.bits
	xs, is := x.Shape(), idx.Shape()
	if xs[len(xs)-1] != K || len(is) != 2 || is[0] != 1 {
		return nil
	}
	P := is[1]
	xrows := 1
	for _, d := range xs[:len(xs)-1] {
		xrows *= d
	}
	if xrows != 1 && xrows != P {
		return nil
	}
	xf, err := m.b.Reshape(x, []int{xrows, K}, m.s)
	if err != nil {
		return nil
	}
	defer xf.Free()
	pairs, err := m.b.Reshape(idx, []int{P}, m.s)
	if err != nil {
		return nil
	}
	defer pairs.Free()
	if swiglu {
		return m.fusedNvfp4GatherSwiglu(xf, e.packed, e.scales, e.globalSc, pairs, e.groupSize, e.bits, e.mode,
			float32(m.cfg.MLPGateSoftcap), float32(m.cfg.MLPUpSoftcap))
	}
	return m.fusedNvfp4GatherMatVec(xf, e.packed, e.scales, e.globalSc, pairs, e.groupSize, e.bits, e.mode)
}

// softcappedSwiGLU computes softcap(gate)*sigmoid(gate)*softcap(up), where
// the sigmoid sees the raw gate.
func (m *Model) softcappedSwiGLU(gate, up tensor.Array) (tensor.Array, error) {
	o := m.o
	cfg := m.cfg

	g, err := o.softcap(gate, float32(cfg.MLPGateSoftcap))
	if err != nil {
		return nil, err
	}
	defer g.Free()

	sig, err := m.b.Sigmoid(gate, m.s)
	if err != nil {
		return nil, fmt.Errorf("swiglu sigmoid: %w", err)
	}
	defer sig.Free()

	gu, err := m.b.Multiply(g, sig, m.s)
	if err != nil {
		return nil, fmt.Errorf("swiglu gate: %w", err)
	}
	defer gu.Free()

	u, err := o.softcap(up, float32(cfg.MLPUpSoftcap))
	if err != nil {
		return nil, err
	}
	defer u.Free()

	out, err := m.b.Multiply(gu, u, m.s)
	if err != nil {
		return nil, fmt.Errorf("swiglu up: %w", err)
	}
	return out, nil
}

// withAxis returns a start/stop vector with value v on axis a.
func withAxis(shape []int, a, v int) []int {
	out := make([]int, len(shape))
	for i := range out {
		if i == a {
			out[i] = v
		}
	}
	return out
}

// withStep returns a stride vector of 1s with step on axis a.
func withStep(shape []int, a, step int) []int {
	out := make([]int, len(shape))
	for i := range out {
		out[i] = 1
	}
	out[a] = step
	return out
}
