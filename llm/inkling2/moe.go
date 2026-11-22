//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"fmt"
	"math"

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
func (m *Model) blockAttention(query, blocks, h tensor.Array) (tensor.Array, error) {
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

	xn, err := o.unweightedRMSNorm(x, float32(m.cfg.RMSNormEPS))
	if err != nil {
		return nil, fmt.Errorf("gate norm x: %w", err)
	}
	defer xn.Free()

	mn, err := o.unweightedRMSNorm(msg, float32(m.cfg.RMSNormEPS))
	if err != nil {
		return nil, fmt.Errorf("gate norm msg: %w", err)
	}
	defer mn.Free()

	// Concatenate along the hidden axis: [B, L, 2H].
	cat, err := m.b.ConcatenateAxis([]tensor.Array{xn, mn}, -1, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate concat: %w", err)
	}
	defer cat.Free()

	rank, err := gate.down.Forward(cat, m.b, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate down_proj: %w", err)
	}
	defer rank.Free()

	forget, err := gate.forget.Forward(rank, m.b, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate forget_proj: %w", err)
	}
	defer forget.Free()
	forget, err = m.b.Tanh(forget, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate forget tanh: %w", err)
	}
	defer forget.Free()

	msgGate, err := gate.message.Forward(rank, m.b, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate message_proj: %w", err)
	}
	defer msgGate.Free()
	msgGate, err = m.b.Tanh(msgGate, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate message tanh: %w", err)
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
// snapshots plus its final hidden state.
func (m *Model) messageInput(prevBlocks, prevH tensor.Array, loopIdx int) (tensor.Array, error) {
	shape := prevH.Shape()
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

	// The bank's hidden state is normalized; the block snapshots already are.
	normH, err := m.o.unweightedRMSNorm(prevH, float32(m.cfg.RMSNormEPS))
	if err != nil {
		return nil, fmt.Errorf("message norm: %w", err)
	}
	defer normH.Free()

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
	o := m.o
	shape := x.Shape()
	seqLen := shape[1]
	hidden := shape[len(shape)-1]

	flat, err := m.b.Reshape(x, []int{seqLen, hidden}, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe reshape: %w", err)
	}
	defer flat.Free()

	// Router logits: [L, numExperts].
	logits, err := mw.gate.Forward(flat, m.b, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe gate: %w", err)
	}
	defer logits.Free()

	// scores = sigmoid(logits); selection uses scores + correction bias.
	scores, err := m.b.Sigmoid(logits, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe scores: %w", err)
	}
	defer scores.Free()

	biased, err := m.b.Add(scores, mw.gateBias, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe bias: %w", err)
	}
	defer biased.Free()

	// Top-k experts per token. The reference partitions -biased at k-1 and
	// takes the first k, which is the same as partitioning biased at
	// numExperts-k and taking the last k, but the argpartition tie-breaking
	// differs, so follow the reference form exactly.
	k := cfg.NumExpertsPerTok
	neg, err := m.b.Negative(biased, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe negate: %w", err)
	}
	defer neg.Free()

	partitioned, err := m.b.ArgPartitionAxis(neg, k-1, -1, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe topk: %w", err)
	}
	defer partitioned.Free()

	idx, err := m.b.Slice(partitioned, []int{0, 0}, []int{seqLen, k}, []int{1, 1}, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe topk slice: %w", err)
	}
	defer idx.Free()

	// Weights: gather the selected scores, normalize, scale by route_scale.
	weights, err := m.b.TakeAlongAxis(scores, idx, 1, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe weight gather: %w", err)
	}
	defer weights.Free()

	wsum, err := m.b.Sum(weights, []int{-1}, true, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe weight sum: %w", err)
	}
	defer wsum.Free()

	normed, err := m.b.Divide(weights, wsum, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe weight norm: %w", err)
	}
	defer normed.Free()

	normed, err = m.b.Multiply(normed, o.scalar(float32(cfg.RouteScale)), m.s)
	if err != nil {
		return nil, fmt.Errorf("moe weight scale: %w", err)
	}
	defer normed.Free()

	// Expert matmuls via gather_qmm: [L, 1, 1, H] x [E, out, in].
	x3, err := m.b.Reshape(flat, []int{seqLen, 1, 1, hidden}, m.s)
	if err != nil {
		return nil, fmt.Errorf("moe x reshape: %w", err)
	}
	defer x3.Free()

	gateUp, err := m.gatherExpert(x3, mw.gateUp, idx)
	if err != nil {
		return nil, fmt.Errorf("moe gate_up: %w", err)
	}
	defer gateUp.Free()

	// The checkpoint interleaves gate and up along the output axis: even
	// columns are gate, odd are up. Split by reshaping to [..., inter, 2].
	inter := cfg.IntermediateSize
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

	act, err := m.softcappedSwiGLU(gatePart, upPart)
	if err != nil {
		return nil, fmt.Errorf("moe swiglu: %w", err)
	}
	defer act.Free()

	// Drop the length-1 axis the split left behind: [..., inter, 1] -> [..., inter].
	actShape := act.Shape()
	act, err = m.b.Reshape(act, actShape[:len(actShape)-1], m.s)
	if err != nil {
		return nil, fmt.Errorf("moe act reshape: %w", err)
	}
	defer act.Free()

	down, err := m.gatherExpert(act, mw.down, idx)
	if err != nil {
		return nil, fmt.Errorf("moe down: %w", err)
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

// gatherExpert dispatches each token to its selected experts.
func (m *Model) gatherExpert(x tensor.Array, e *expertWeight, idx tensor.Array) (tensor.Array, error) {
	out, err := m.b.GatherQuantizedMatMul(x, e.packed, e.scales, nil, e.globalSc, nil, idx,
		true, e.groupSize, e.bits, e.mode, false, m.s)
	if err != nil {
		return nil, fmt.Errorf("gather_qmm: %w", err)
	}
	return out, nil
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
