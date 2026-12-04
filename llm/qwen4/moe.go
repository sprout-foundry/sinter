//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// sparseMoeBlock is the MoE MLP: a top-k router over routed experts plus an
// always-on shared expert. Routed weights are stacked per expert
// ([experts, out, in]) and dispatched with gather_qmm.
//
//	logits = gate(x); w = softmax(top_k(logits))
//	y = sum_e w_e * down(silu(gate_e(x)) * up_e(x)))
//	out = y + sigmoid(shared_expert_gate(x)) * shared_expert(x)
type sparseMoeBlock struct {
	gate           *llm.Linear // [hidden, num_experts], never quantized
	switchInProj   *llm.Linear // routed gate|up merged along the intermediate axis
	switchDownProj *llm.Linear
	sharedInProj   *llm.Linear // shared gate|up|expert_gate merged
	sharedDownProj *llm.Linear

	numExpertsPerTok int
	interSize        int
	sharedInterSize  int
}

func (m *sparseMoeBlock) loadWeights(ld *loader, prefix string) error {
	p := prefix + ".mlp"
	load := func(suffix string) (*llm.Linear, error) {
		return ld.linear(p + suffix)
	}
	b, s := ld.b, ld.s
	var err error
	if m.gate, err = load(".gate"); err != nil {
		return fmt.Errorf("moe gate: %w", err)
	}
	switchGate, err := load(".switch_mlp.gate_proj")
	if err != nil {
		return fmt.Errorf("moe switch gate_proj: %w", err)
	}
	switchUp, err := load(".switch_mlp.up_proj")
	if err != nil {
		return fmt.Errorf("moe switch up_proj: %w", err)
	}
	if m.switchInProj, err = llm.MergeLinearsAxis(b, s, 1, switchGate, switchUp); err != nil {
		switchGate.Free()
		switchUp.Free()
		return fmt.Errorf("merge switch gate|up: %w", err)
	}
	if m.switchDownProj, err = load(".switch_mlp.down_proj"); err != nil {
		return fmt.Errorf("moe switch down_proj: %w", err)
	}
	if m.switchInProj.IsQuantized() {
		m.interSize = m.switchInProj.QW().Shape()[1] / 2
	} else {
		m.interSize = m.switchInProj.WT().Shape()[1] / 2
	}

	sharedGate, err := load(".shared_expert.gate_proj")
	if err != nil {
		return fmt.Errorf("moe shared gate_proj: %w", err)
	}
	sharedUp, err := load(".shared_expert.up_proj")
	if err != nil {
		return fmt.Errorf("moe shared up_proj: %w", err)
	}
	sharedExpertGate, err := load(".shared_expert_gate")
	if err != nil {
		return fmt.Errorf("moe shared_expert_gate: %w", err)
	}
	if m.sharedInProj, err = llm.MergeLinears(b, s, sharedGate, sharedUp, sharedExpertGate); err != nil {
		sharedGate.Free()
		sharedUp.Free()
		sharedExpertGate.Free()
		return fmt.Errorf("merge shared expert: %w", err)
	}
	if m.sharedDownProj, err = load(".shared_expert.down_proj"); err != nil {
		return fmt.Errorf("moe shared down_proj: %w", err)
	}
	if m.sharedInProj.IsQuantized() {
		m.sharedInterSize = m.sharedInProj.QW().Shape()[0] / 2
	} else {
		m.sharedInterSize = m.sharedInProj.WT().Shape()[1] / 2
	}
	return nil
}

func (m *sparseMoeBlock) free() {
	for _, l := range []*llm.Linear{m.gate, m.switchInProj, m.switchDownProj, m.sharedInProj, m.sharedDownProj} {
		if l != nil {
			l.Free()
		}
	}
}

// router picks the top-k experts and returns their indices [BS, k] with
// weights that sum to one: the softmax over the selected logits.
func (m *sparseMoeBlock) router(xFlat tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, tensor.Array, error) {
	k := m.numExpertsPerTok
	BS := xFlat.Shape()[0]

	logits, err := m.gate.Forward(xFlat, b, s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe gate: %w", err)
	}
	defer logits.Free()

	// argpartition with kth=-k leaves the top-k in the last k slots.
	partIdx, err := b.ArgPartitionAxis(logits, -k, -1, s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe argpartition: %w", err)
	}
	defer partIdx.Free()

	numExperts := logits.Shape()[1]
	inds, err := b.Slice(partIdx, []int{0, numExperts - k}, []int{BS, numExperts}, []int{1, 1}, s)
	if err != nil {
		return nil, nil, fmt.Errorf("moe slice indices: %w", err)
	}

	sel, err := b.TakeAlongAxis(logits, inds, -1, s)
	if err != nil {
		inds.Free()
		return nil, nil, fmt.Errorf("moe take_along_axis: %w", err)
	}
	weights, err := b.SoftmaxAxis(sel, -1, s)
	sel.Free()
	if err != nil {
		inds.Free()
		return nil, nil, fmt.Errorf("moe softmax: %w", err)
	}
	return inds, weights, nil
}

// forward runs the MoE block over x [.., hidden]; the result has x's shape.
func (m *sparseMoeBlock) forward(x tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	xShape := x.Shape()
	H := xShape[len(xShape)-1]
	xFlat, err := b.Reshape(x, []int{-1, H}, s)
	if err != nil {
		return nil, fmt.Errorf("moe reshape x: %w", err)
	}
	defer xFlat.Free()
	BS := xFlat.Shape()[0]
	k := m.numExpertsPerTok

	inds, weights, err := m.router(xFlat, b, s)
	if err != nil {
		return nil, err
	}
	defer inds.Free()
	defer weights.Free()

	// Routed experts: lhs [BS, 1, 1, H] broadcasts against rhs indices [BS, k].
	x4d, err := b.Reshape(xFlat, []int{BS, 1, 1, H}, s)
	if err != nil {
		return nil, fmt.Errorf("moe reshape x4d: %w", err)
	}
	defer x4d.Free()

	gather := func(l *llm.Linear, in tensor.Array) (tensor.Array, error) {
		return b.GatherQuantizedMatMul(in, l.QW(), l.QScales(), l.QBiases(), nil, nil, inds, true, l.QGroupSize(), l.QBits(), l.QMode(), false, s)
	}
	both, err := gather(m.switchInProj, x4d)
	if err != nil {
		return nil, fmt.Errorf("moe gather gate_up: %w", err)
	}
	defer both.Free()
	gateOut, err := sliceLast(b, s, both, 0, m.interSize)
	if err != nil {
		return nil, fmt.Errorf("moe split gate: %w", err)
	}
	defer gateOut.Free()
	upOut, err := sliceLast(b, s, both, m.interSize, 2*m.interSize)
	if err != nil {
		return nil, fmt.Errorf("moe split up: %w", err)
	}
	defer upOut.Free()

	act, err := llm.SwiGLU(upOut, gateOut, b, s)
	if err != nil {
		return nil, fmt.Errorf("moe swiglu: %w", err)
	}
	defer act.Free()

	down, err := gather(m.switchDownProj, act)
	if err != nil {
		return nil, fmt.Errorf("moe gather down_proj: %w", err)
	}
	defer down.Free()

	// [BS, k, 1, H] * [BS, k, 1, 1], summed over experts -> [BS, 1, H].
	scoreW, err := b.Reshape(weights, []int{BS, k, 1, 1}, s)
	if err != nil {
		return nil, fmt.Errorf("moe reshape weights: %w", err)
	}
	defer scoreW.Free()
	weighted, err := b.Multiply(down, scoreW, s)
	if err != nil {
		return nil, fmt.Errorf("moe weight: %w", err)
	}
	defer weighted.Free()
	summed, err := b.Sum(weighted, []int{1}, false, s)
	if err != nil {
		return nil, fmt.Errorf("moe sum: %w", err)
	}
	defer summed.Free()
	routed, err := b.Reshape(summed, []int{BS, H}, s)
	if err != nil {
		return nil, fmt.Errorf("moe reshape routed: %w", err)
	}
	defer routed.Free()

	shared, err := m.sharedForward(xFlat, b, s)
	if err != nil {
		return nil, err
	}
	defer shared.Free()

	result, err := b.Add(routed, shared, s)
	if err != nil {
		return nil, fmt.Errorf("moe add shared: %w", err)
	}
	if len(xShape) == 3 {
		defer result.Free()
		return b.Reshape(result, xShape, s)
	}
	return result, nil
}

// sharedForward is sigmoid(shared_expert_gate(x)) * shared_expert(x). The
// shared gate, up and expert-gate projections are merged into one matmul.
func (m *sparseMoeBlock) sharedForward(xFlat tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	all, err := m.sharedInProj.Forward(xFlat, b, s)
	if err != nil {
		return nil, fmt.Errorf("moe shared in_proj: %w", err)
	}
	defer all.Free()
	inter := m.sharedInterSize
	gate, err := sliceLast(b, s, all, 0, inter)
	if err != nil {
		return nil, fmt.Errorf("moe shared split gate: %w", err)
	}
	defer gate.Free()
	up, err := sliceLast(b, s, all, inter, 2*inter)
	if err != nil {
		return nil, fmt.Errorf("moe shared split up: %w", err)
	}
	defer up.Free()
	expertGate, err := sliceLast(b, s, all, 2*inter, 2*inter+1)
	if err != nil {
		return nil, fmt.Errorf("moe shared split expert_gate: %w", err)
	}
	defer expertGate.Free()

	act, err := llm.SwiGLU(up, gate, b, s)
	if err != nil {
		return nil, fmt.Errorf("moe shared swiglu: %w", err)
	}
	defer act.Free()
	sharedOut, err := m.sharedDownProj.Forward(act, b, s)
	if err != nil {
		return nil, fmt.Errorf("moe shared down: %w", err)
	}
	defer sharedOut.Free()

	g, err := b.Sigmoid(expertGate, s)
	if err != nil {
		return nil, fmt.Errorf("moe shared sigmoid: %w", err)
	}
	defer g.Free()
	return b.Multiply(g, sharedOut, s)
}
