//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen35

import (
	"fmt"
	"os"
	"strings"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// sparseMoeBlock implements the Mixture-of-Experts MLP for Qwen3.6-MoE.
// Each layer has N experts (K active per token) plus a shared expert.
// The router (gate) selects which K experts process each token.
//
// Expert weights are packed into 3D quantized tensors:
//
//	switch_mlp.gate_proj: [num_experts, intermediate, hidden_packed]
//	switch_mlp.up_proj:   [num_experts, intermediate, hidden_packed]
//	switch_mlp.down_proj: [num_experts, hidden, intermediate_packed]
//
// gather_qmm dispatches each token to its selected expert in one batched op.
type sparseMoeBlock struct {
	gate             *llm.Linear // [hidden, num_experts]
	switchGateProj   *llm.Linear // [num_experts, intermediate, hidden] packed
	switchUpProj     *llm.Linear
	switchDownProj   *llm.Linear
	sharedGateProj   *llm.Linear
	sharedUpProj     *llm.Linear
	sharedDownProj   *llm.Linear
	sharedExpertGate *llm.Linear // [hidden, 1]

	numExperts       int
	numExpertsPerTok int
	normTopkProb     bool

	// switchInProj is the routed gate_proj and up_proj merged along the
	// intermediate axis: one gather_qmm instead of two. Both read the same
	// x and differ only in which half of the intermediate axis they produce.
	// nil when the merge was declined (mixed quantization); the separate
	// switchGateProj/switchUpProj then stay in place.
	switchInProj *llm.Linear
	interSize    int

	// sharedInProj is the shared expert's gate_proj, up_proj and
	// shared_expert_gate merged into one matvec: all three read the same x
	// and each produces disjoint output rows. Two fewer launches per layer,
	// 40 layers deep. nil when the merge was declined (mixed quantization,
	// or a LoRA adapter covering only some of them).
	sharedInProj    *llm.Linear
	sharedInterSize int
}

func (m *sparseMoeBlock) loadWeights(sf *llm.SafetensorsFile, prefix string, b tensor.Backend, s tensor.Stream, quant *llm.QuantConfig, lora *llm.LoraAdapter, mergedClasses map[string]bool) error {
	var err error
	p := prefix + ".mlp"

	// load merges the shared-expert projections when the adapter covers them
	// (routed switch_mlp experts are never LoRA targets).
	load := func(name string) (*llm.Linear, error) {
		base := strings.TrimSuffix(name, ".weight")
		l, err := llm.LoadLinearLora(sf, name, b, s, quant, lora)
		if err != nil {
			return nil, err
		}
		if l != nil && strings.Contains(base, "shared_expert") {
			mergedClasses["shared_expert"] = true
		}
		return l, nil
	}

	if m.gate, err = llm.LoadLinear(sf, p+".gate.weight", b, s, quant); err != nil {
		return fmt.Errorf("moe gate: %w", err)
	}
	if m.switchGateProj, err = llm.LoadLinear(sf, p+".switch_mlp.gate_proj.weight", b, s, quant); err != nil {
		return fmt.Errorf("moe switch gate_proj: %w", err)
	}
	if m.switchUpProj, err = llm.LoadLinear(sf, p+".switch_mlp.up_proj.weight", b, s, quant); err != nil {
		return fmt.Errorf("moe switch up_proj: %w", err)
	}
	if m.switchDownProj, err = llm.LoadLinear(sf, p+".switch_mlp.down_proj.weight", b, s, quant); err != nil {
		return fmt.Errorf("moe switch down_proj: %w", err)
	}
	if m.sharedGateProj, err = load(p + ".shared_expert.gate_proj.weight"); err != nil {
		return fmt.Errorf("moe shared gate_proj: %w", err)
	}
	if m.sharedUpProj, err = load(p + ".shared_expert.up_proj.weight"); err != nil {
		return fmt.Errorf("moe shared up_proj: %w", err)
	}
	if m.sharedDownProj, err = load(p + ".shared_expert.down_proj.weight"); err != nil {
		return fmt.Errorf("moe shared down_proj: %w", err)
	}
	if m.sharedExpertGate, err = llm.LoadLinear(sf, p+".shared_expert_gate.weight", b, s, quant); err != nil {
		return fmt.Errorf("moe shared_expert_gate: %w", err)
	}

	m.numExperts = m.switchGateProj.NumExperts()
	if m.switchGateProj.IsQuantized() {
		m.interSize = m.switchGateProj.QW().Shape()[1]
	} else {
		m.interSize = m.switchGateProj.WT().Shape()[2]
	}

	// Merge the routed gate and up experts along the intermediate axis, so
	// the two gather_qmm calls become one. Both read the same x and produce
	// disjoint halves of the intermediate axis. MergeLinearsAxis declines
	// when the two are quantized differently, leaving them separate.
	if merged, mErr := llm.MergeLinearsAxis(b, s, 1, m.switchGateProj, m.switchUpProj); mErr == nil {
		m.switchInProj = merged
		m.switchGateProj.Free()
		m.switchUpProj.Free()
		m.switchGateProj, m.switchUpProj = nil, nil
	}

	// Merge the shared expert's gate, up and expert-gate projections the same
	// way. All three read x and write disjoint output rows, so one matvec
	// replaces three. Declines (leaving them separate) on mixed quantization.
	if m.sharedGateProj.IsQuantized() {
		m.sharedInterSize = m.sharedGateProj.QW().Shape()[0]
	} else {
		m.sharedInterSize = m.sharedGateProj.WT().Shape()[1]
	}
	if merged, mErr := llm.MergeLinears(b, s, m.sharedGateProj, m.sharedUpProj, m.sharedExpertGate); mErr == nil {
		m.sharedInProj = merged
		m.sharedGateProj.Free()
		m.sharedUpProj.Free()
		m.sharedExpertGate.Free()
		m.sharedGateProj, m.sharedUpProj, m.sharedExpertGate = nil, nil, nil
	}
	return nil
}

func (m *sparseMoeBlock) free() {
	if m == nil {
		return
	}
	if m.gate != nil {
		m.gate.Free()
	}
	if m.switchGateProj != nil {
		m.switchGateProj.Free()
	}
	if m.switchUpProj != nil {
		m.switchUpProj.Free()
	}
	if m.switchInProj != nil {
		m.switchInProj.Free()
	}
	if m.switchDownProj != nil {
		m.switchDownProj.Free()
	}
	if m.sharedInProj != nil {
		m.sharedInProj.Free()
	}
	if m.sharedGateProj != nil {
		m.sharedGateProj.Free()
	}
	if m.sharedUpProj != nil {
		m.sharedUpProj.Free()
	}
	if m.sharedDownProj != nil {
		m.sharedDownProj.Free()
	}
	if m.sharedExpertGate != nil {
		m.sharedExpertGate.Free()
	}
}

// sharedExpertForward runs the always-on shared expert branch:
// sigmoid(shared_expert_gate(x)) * shared_expert(x).
func (m *sparseMoeBlock) sharedExpertForward(xFlat tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	var sharedGate, sharedUp, sharedGateLogit tensor.Array
	if m.sharedInProj != nil {
		// Merged: gate | up | expert-gate in one matvec, split back out.
		all, err := m.sharedInProj.Forward(xFlat, b, s)
		if err != nil {
			return nil, fmt.Errorf("moe shared in_proj: %w", err)
		}
		defer all.Free()
		shape := all.Shape()
		inter := m.sharedInterSize
		slice := func(from, to int) (tensor.Array, error) {
			start := make([]int, len(shape))
			stop := make([]int, len(shape))
			copy(stop, shape)
			start[len(shape)-1] = from
			stop[len(shape)-1] = to
			strides := make([]int, len(shape))
			for i := range strides {
				strides[i] = 1
			}
			return b.Slice(all, start, stop, strides, s)
		}
		if sharedGate, err = slice(0, inter); err != nil {
			return nil, fmt.Errorf("moe shared split gate: %w", err)
		}
		defer sharedGate.Free()
		if sharedUp, err = slice(inter, 2*inter); err != nil {
			return nil, fmt.Errorf("moe shared split up: %w", err)
		}
		defer sharedUp.Free()
		if sharedGateLogit, err = slice(2*inter, 2*inter+1); err != nil {
			return nil, fmt.Errorf("moe shared split gate_logit: %w", err)
		}
		defer sharedGateLogit.Free()
	} else {
		var err error
		sharedGate, err = m.sharedGateProj.Forward(xFlat, b, s)
		if err != nil {
			return nil, fmt.Errorf("moe shared gate: %w", err)
		}
		defer sharedGate.Free()
		sharedUp, err = m.sharedUpProj.Forward(xFlat, b, s)
		if err != nil {
			return nil, fmt.Errorf("moe shared up: %w", err)
		}
		defer sharedUp.Free()
		sharedGateLogit, err = m.sharedExpertGate.Forward(xFlat, b, s)
		if err != nil {
			return nil, fmt.Errorf("moe shared_expert_gate: %w", err)
		}
		defer sharedGateLogit.Free()
	}

	sharedAct, err := llm.SwiGLU(sharedUp, sharedGate, b, s)
	if err != nil {
		return nil, fmt.Errorf("moe shared swiglu: %w", err)
	}
	defer sharedAct.Free()
	sharedOut, err := m.sharedDownProj.Forward(sharedAct, b, s)
	if err != nil {
		return nil, fmt.Errorf("moe shared down: %w", err)
	}
	defer sharedOut.Free()

	sharedGateSigmoid, err := b.Sigmoid(sharedGateLogit, s)
	if err != nil {
		return nil, fmt.Errorf("moe shared sigmoid: %w", err)
	}
	defer sharedGateSigmoid.Free()
	return b.Multiply(sharedGateSigmoid, sharedOut, s)
}

// router runs the top-k expert selection: softmax over the expert logits,
// argpartition for the top k, then the selected scores normalized to sum to
// one. Returns the k expert indices [BS, k] and their normalized weights.
func (m *sparseMoeBlock) router(xFlat tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, tensor.Array, error) {
	k := m.numExpertsPerTok
	BS := xFlat.Shape()[0]

	gates, err := m.gate.Forward(xFlat, b, s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe gate: %w", err)
	}
	defer gates.Free()

	if ps, ok := b.(interface {
		SoftmaxAxisPrecise(tensor.Array, int, tensor.Stream) (tensor.Array, error)
	}); ok {
		gates, err = ps.SoftmaxAxisPrecise(gates, -1, s)
	} else {
		gates, err = b.SoftmaxAxis(gates, -1, s)
	}
	if err != nil {
		return nil, nil, fmt.Errorf("moe softmax: %w", err)
	}
	defer gates.Free()

	// argpartition with kth=-k puts the top-k elements at the end of the
	// axis (verified against MLX: argpartition(-3) on a 10-expert row
	// returns the top-3 in the last 3 slots). Slice the LAST k indices.
	partIdx, err := b.ArgPartitionAxis(gates, -k, -1, s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe argpartition: %w", err)
	}
	defer partIdx.Free()

	numExperts := gates.Shape()[1]
	inds, err := b.Slice(partIdx, []int{0, numExperts - k}, []int{BS, numExperts}, []int{1, 1}, s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe slice indices: %w", err)
	}

	scores, err := b.TakeAlongAxis(gates, inds, -1, s)
	if err != nil {
		inds.Free()
		return nil, nil, fmt.Errorf("moe take_along_axis: %w", err)
	}

	// Qwen3-MoE always normalizes the top-k router scores (softmax top-k
	// weights sum to < 1; the reference divides by their sum so the routed
	// branch keeps the shared branch's scale). mlx-lm qwen3_moe.py does
	// this unconditionally — norm_topk_prob in config is a Gemma-style flag
	// this family does not set.
	scoreSum, err := b.Sum(scores, []int{-1}, true, s)
	if err != nil {
		inds.Free()
		scores.Free()
		return nil, nil, fmt.Errorf("moe score sum: %w", err)
	}
	defer scoreSum.Free()
	normalized, err := b.Divide(scores, scoreSum, s)
	scores.Free()
	if err != nil {
		inds.Free()
		return nil, nil, fmt.Errorf("moe score norm: %w", err)
	}

	// SINTER_MOE_SORTED=1: sort each token's expert indices ascending and
	// permute the scores to match. gather_qmm's sorted_indices hint assumes
	// the rhs indices are ordered, giving the gathered weight rows locality.
	// The gather output rows follow the indices' order, so every use of inds
	// (gate_up and down gathers) and of scores (the final weighting) must
	// see the SAME permutation or the wrong score lands on the wrong expert.
	if os.Getenv("SINTER_MOE_SORTED") == "1" {
		if sa, ok := b.(interface {
			ArgSortAxis(tensor.Array, int, tensor.Stream) (tensor.Array, error)
		}); ok {
			perm, err := sa.ArgSortAxis(inds, -1, s)
			if err != nil {
				normalized.Free()
				inds.Free()
				return nil, nil, fmt.Errorf("moe argsort: %w", err)
			}
			defer perm.Free()
			sorted, err := b.TakeAlongAxis(inds, perm, -1, s)
			if err != nil {
				normalized.Free()
				inds.Free()
				return nil, nil, fmt.Errorf("moe sort take: %w", err)
			}
			permScores, err := b.TakeAlongAxis(normalized, perm, -1, s)
			if err != nil {
				sorted.Free()
				normalized.Free()
				inds.Free()
				return nil, nil, fmt.Errorf("moe score permute: %w", err)
			}
			normalized.Free()
			inds.Free()
			return sorted, permScores, nil
		}
	}
	return inds, normalized, nil
}

// forward runs the MoE MLP with proper top-k routing.
//
//  1. gates = softmax(gate(x))              [B, S, num_experts]
//  2. inds = argpartition(gates, -k)[-k:]   [B, S, k]
//  3. scores = take_along_axis(gates, inds) [B, S, k]
//  4. normalize scores if norm_topk_prob
//  5. y = switch_mlp(x, inds) * scores      [B, S, hidden]
//  6. shared_y = sigmoid(shared_expert_gate(x)) * shared_expert(x)
//  7. y = y + shared_y
//
// moeVariant reports which internal op group the scratch SINTER_MOE_VARIANT
// diagnostic switches off. Each variant keeps the block's output shape so the
// surrounding chain traces unchanged; numerics change, so these are
// timing-only experiments.
func moeVariant(what string) bool { return os.Getenv("SINTER_MOE_VARIANT") == what }

func (m *sparseMoeBlock) forward(x tensor.Array, q *Qwen35) (tensor.Array, error) {
	s := q.stream
	b := q.backend
	k := m.numExpertsPerTok

	// Flatten x to [BS, H] for matmuls
	xShape := x.Shape()
	lastDim := xShape[len(xShape)-1]
	xFlat, err := b.Reshape(x, []int{-1, lastDim}, s)
	if err != nil {
		return nil, fmt.Errorf("moe reshape x: %w", err)
	}
	defer xFlat.Free()
	BS := xFlat.Shape()[0]

	// --- Router ---
	var inds, scores tensor.Array
	if moeVariant("norouter") {
		// Scratch ablation: replace the router chain (gate matvec, softmax,
		// argpartition, slice, take-along-axis, sum, divide) with constants.
		inds, err = b.Zeros([]int{BS, k}, tensor.Int32, s)
		if err != nil {
			return nil, fmt.Errorf("moe ablation inds: %w", err)
		}
		scores, err = b.Zeros([]int{BS, k}, tensor.BFloat16, s)
		if err != nil {
			inds.Free()
			return nil, fmt.Errorf("moe ablation scores: %w", err)
		}
	} else {
		inds, scores, err = m.router(xFlat, b, s)
		if err != nil {
			return nil, err
		}
	}
	defer inds.Free()
	defer scores.Free()

	// --- Shared expert (always runs) ---
	sharedOut, err := m.sharedExpertForward(xFlat, b, s)
	if err != nil {
		return nil, err
	}
	defer sharedOut.Free()

	if moeVariant("norouted") {
		// Scratch ablation: skip the routed experts entirely (both gathers,
		// the SwiGLU between them, and the score weighting).
		if len(xShape) == 3 {
			return b.Reshape(sharedOut, xShape, s)
		}
		return sharedOut, nil
	}
	if moeVariant("noshared") {
		// Scratch ablation: skip the always-on shared expert. It is replaced
		// by zeros of the same shape so the final add still traces.
		sharedOut.Free()
		sharedOut, err = b.Zeros([]int{BS, lastDim}, tensor.BFloat16, s)
		if err != nil {
			return nil, fmt.Errorf("moe ablation shared: %w", err)
		}
	}

	// --- Routed experts via gather_qmm ---
	if BS*k >= moeSortMinPairs && os.Getenv("SINTER_MOE_SORT") != "0" && !moeVariant("nosum") {
		downSorted, err := m.routedSorted(xFlat, inds, BS, k, lastDim, b, s)
		if err != nil {
			return nil, err
		}
		if downSorted != nil {
			defer downSorted.Free()
			return m.combineRouted(downSorted, scores, sharedOut, xShape, BS, k, lastDim, b, s)
		}
	}

	// x must be [BS, 1, 1, H]: the lhs batch dims [BS, 1] broadcast against
	// the rhs_indices [BS, k] to produce per-token-per-expert outputs
	// [BS, k, 1, ...] (mlx-lm SwitchGLU does mx.expand_dims(x, (-2, -3))).
	// A 3D [BS, 1, H] lhs has batch dims [BS] and fails to broadcast with
	// [BS, k].
	x4d, err := b.Reshape(xFlat, []int{BS, 1, 1, lastDim}, s)
	if err != nil {
		return nil, fmt.Errorf("moe reshape x4d: %w", err)
	}
	defer x4d.Free()

	// SINTER_MOE_SORTED=1 (see router): indices arrive sorted, so tell
	// gather_qmm it may rely on that ordering.
	sortedGather := os.Getenv("SINTER_MOE_SORTED") == "1"

	var gateOut, upOut tensor.Array
	if m.switchInProj != nil {
		// Merged gate+up: one gather produces both halves of the
		// intermediate axis, split back out here.
		both, err := b.GatherQuantizedMatMul(x4d, m.switchInProj.QW(), m.switchInProj.QScales(), m.switchInProj.QBiases(), nil, nil, inds, true, m.switchInProj.QGroupSize(), m.switchInProj.QBits(), m.switchInProj.QMode(), sortedGather, s)
		if err != nil {
			return nil, fmt.Errorf("moe gather gate_up: %w", err)
		}
		defer both.Free()
		shape := both.Shape()
		strides := make([]int, len(shape))
		for i := range strides {
			strides[i] = 1
		}
		startGate := make([]int, len(shape))
		stopGate := append([]int{}, shape...)
		stopGate[len(shape)-1] = m.interSize
		startUp := append([]int{}, startGate...)
		startUp[len(shape)-1] = m.interSize
		if gateOut, err = b.Slice(both, startGate, stopGate, strides, s); err != nil {
			return nil, fmt.Errorf("moe split gate: %w", err)
		}
		if upOut, err = b.Slice(both, startUp, shape, strides, s); err != nil {
			gateOut.Free()
			return nil, fmt.Errorf("moe split up: %w", err)
		}
	} else {
		if gateOut, err = b.GatherQuantizedMatMul(x4d, m.switchGateProj.QW(), m.switchGateProj.QScales(), m.switchGateProj.QBiases(), nil, nil, inds, true, m.switchGateProj.QGroupSize(), m.switchGateProj.QBits(), m.switchGateProj.QMode(), sortedGather, s); err != nil {
			return nil, fmt.Errorf("moe gather gate_proj: %w", err)
		}
		if upOut, err = b.GatherQuantizedMatMul(x4d, m.switchUpProj.QW(), m.switchUpProj.QScales(), m.switchUpProj.QBiases(), nil, nil, inds, true, m.switchUpProj.QGroupSize(), m.switchUpProj.QBits(), m.switchUpProj.QMode(), sortedGather, s); err != nil {
			gateOut.Free()
			return nil, fmt.Errorf("moe gather up_proj: %w", err)
		}
	}
	defer gateOut.Free()
	defer upOut.Free()

	// SwiGLU: silu(gate) * up
	actOut, err := llm.SwiGLU(upOut, gateOut, b, s)
	if err != nil {
		return nil, fmt.Errorf("moe switch swiglu: %w", err)
	}
	defer actOut.Free()

	downOut, err := b.GatherQuantizedMatMul(actOut, m.switchDownProj.QW(), m.switchDownProj.QScales(), m.switchDownProj.QBiases(), nil, nil, inds, true, m.switchDownProj.QGroupSize(), m.switchDownProj.QBits(), m.switchDownProj.QMode(), sortedGather, s)
	if err != nil {
		return nil, fmt.Errorf("moe gather down_proj: %w", err)
	}
	defer downOut.Free()

	// downOut shape: [BS, k, 1, H]
	if moeVariant("nosum") {
		// Scratch ablation: skip the score weighting and the sum over the
		// expert axis, taking expert 0's slice instead. Isolates the
		// elementwise/sum overhead from the gathers themselves.
		sliced, err := b.Slice(downOut, []int{0, 0, 0, 0}, []int{BS, 1, 1, lastDim}, []int{1, 1, 1, 1}, s)
		if err != nil {
			return nil, fmt.Errorf("moe ablation slice: %w", err)
		}
		defer sliced.Free()
		routedOut, err := b.Reshape(sliced, []int{BS, lastDim}, s)
		if err != nil {
			return nil, fmt.Errorf("moe ablation reshape: %w", err)
		}
		defer routedOut.Free()
		result, err := b.Add(routedOut, sharedOut, s)
		if err != nil {
			return nil, fmt.Errorf("moe add shared: %w", err)
		}
		if len(xShape) == 3 {
			return b.Reshape(result, xShape, s)
		}
		return result, nil
	}

	return m.combineRouted(downOut, scores, sharedOut, xShape, BS, k, lastDim, b, s)
}

// combineRouted weights the per-expert outputs downOut [BS, k, 1, H] by their
// router scores, sums over the experts and adds the shared expert.
func (m *sparseMoeBlock) combineRouted(downOut, scores, sharedOut tensor.Array, xShape []int, BS, k, lastDim int, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	// Weight by scores: scores [BS, k] → [BS, k, 1, 1] to broadcast over H
	scoreWeights, err := b.Reshape(scores, []int{BS, k, 1, 1}, s)
	if err != nil {
		return nil, fmt.Errorf("moe reshape scores: %w", err)
	}
	defer scoreWeights.Free()

	weightedOut, err := b.Multiply(downOut, scoreWeights, s)
	if err != nil {
		return nil, fmt.Errorf("moe weight: %w", err)
	}
	defer weightedOut.Free()

	// Sum over experts: [BS, 1, H]
	summedOut, err := b.Sum(weightedOut, []int{1}, false, s)
	if err != nil {
		return nil, fmt.Errorf("moe sum: %w", err)
	}
	defer summedOut.Free()

	// y = routed + shared — drop the unit expert axis for the add
	routedOut, err := b.Reshape(summedOut, []int{BS, lastDim}, s)
	if err != nil {
		return nil, fmt.Errorf("moe reshape routed: %w", err)
	}
	defer routedOut.Free()

	result, err := b.Add(routedOut, sharedOut, s)
	if err != nil {
		return nil, fmt.Errorf("moe add shared: %w", err)
	}

	// Reshape back to original input shape
	if len(xShape) == 3 {
		return b.Reshape(result, xShape, s)
	}
	return result, nil
}

// moeSortMinPairs is mlx-lm SwitchGLU's threshold (indices.size >= 64) for
// sorting the routed (token, expert) pairs: below it — decode — the sort costs
// more than it saves.
const moeSortMinPairs = 64

// routedSorted runs the routed experts with the (token, expert) pairs sorted
// by expert, as mlx-lm's SwitchGLU does for prefill. With sorted indices,
// gather_qmm walks each expert's rows as one contiguous matmul instead of a
// matvec per pair that re-reads the expert's weights. Returns [BS, k, 1, H]
// in the original pair order, or nil when the backend cannot sort.
func (m *sparseMoeBlock) routedSorted(xFlat, inds tensor.Array, BS, k, H int, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	sorter, ok := b.(interface {
		ArgSortAxis(tensor.Array, int, tensor.Stream) (tensor.Array, error)
	})
	if !ok {
		return nil, nil
	}
	n := BS * k
	var owned []tensor.Array
	defer func() {
		for _, a := range owned {
			a.Free()
		}
	}()
	keep := func(a tensor.Array, err error) (tensor.Array, error) {
		if err == nil {
			owned = append(owned, a)
		}
		return a, err
	}

	flat, err := keep(b.Reshape(inds, []int{n}, s))
	if err != nil {
		return nil, fmt.Errorf("moe sort flatten: %w", err)
	}
	order, err := keep(sorter.ArgSortAxis(flat, 0, s))
	if err != nil {
		return nil, fmt.Errorf("moe sort order: %w", err)
	}
	inverse, err := keep(sorter.ArgSortAxis(order, 0, s))
	if err != nil {
		return nil, fmt.Errorf("moe sort inverse: %w", err)
	}
	sortedInds, err := keep(b.TakeAlongAxis(flat, order, 0, s))
	if err != nil {
		return nil, fmt.Errorf("moe sort take: %w", err)
	}
	// Pair p belongs to token p / k: repeat each token index k times and
	// permute it like the pairs.
	tokens, err := keep(b.Arange(0, float64(BS), 1, tensor.UInt32, s))
	if err != nil {
		return nil, fmt.Errorf("moe sort arange: %w", err)
	}
	pairTokens, err := keep(b.RepeatAxis(tokens, k, 0, s))
	if err != nil {
		return nil, fmt.Errorf("moe sort repeat: %w", err)
	}
	tokenIdx, err := keep(b.TakeAlongAxis(pairTokens, order, 0, s))
	if err != nil {
		return nil, fmt.Errorf("moe sort token index: %w", err)
	}
	xs, err := keep(b.GatherAxis(xFlat, tokenIdx, 0, []int{1, H}, s))
	if err != nil {
		return nil, fmt.Errorf("moe sort gather x: %w", err)
	}

	gather := func(x tensor.Array, l *llm.Linear) (tensor.Array, error) {
		return keep(b.GatherQuantizedMatMul(x, l.QW(), l.QScales(), l.QBiases(), nil, nil, sortedInds, true, l.QGroupSize(), l.QBits(), l.QMode(), true, s))
	}
	var gateOut, upOut tensor.Array
	if m.switchInProj != nil {
		both, err := gather(xs, m.switchInProj)
		if err != nil {
			return nil, fmt.Errorf("moe sorted gate_up: %w", err)
		}
		shape := both.Shape()
		strides := []int{1, 1, 1}
		if gateOut, err = keep(b.Slice(both, []int{0, 0, 0}, []int{shape[0], shape[1], m.interSize}, strides, s)); err != nil {
			return nil, fmt.Errorf("moe sorted split gate: %w", err)
		}
		if upOut, err = keep(b.Slice(both, []int{0, 0, m.interSize}, shape, strides, s)); err != nil {
			return nil, fmt.Errorf("moe sorted split up: %w", err)
		}
	} else {
		if gateOut, err = gather(xs, m.switchGateProj); err != nil {
			return nil, fmt.Errorf("moe sorted gate_proj: %w", err)
		}
		if upOut, err = gather(xs, m.switchUpProj); err != nil {
			return nil, fmt.Errorf("moe sorted up_proj: %w", err)
		}
	}
	act, err := keep(llm.SwiGLU(upOut, gateOut, b, s))
	if err != nil {
		return nil, fmt.Errorf("moe sorted swiglu: %w", err)
	}
	down, err := gather(act, m.switchDownProj)
	if err != nil {
		return nil, fmt.Errorf("moe sorted down_proj: %w", err)
	}
	unsorted, err := keep(b.GatherAxis(down, inverse, 0, []int{1, 1, H}, s))
	if err != nil {
		return nil, fmt.Errorf("moe sort unsort: %w", err)
	}
	return b.Reshape(unsorted, []int{BS, k, 1, H}, s)
}
