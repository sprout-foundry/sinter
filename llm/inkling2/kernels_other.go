//go:build cgo && linux && ggml && (arm64 || amd64)

package inkling2

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

func (m *Model) fusedBlockAttention(query, blocks, h tensor.Array) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) fusedBlockAttentionNorm(query, blocks, h tensor.Array, eps float32) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) fusedMessageGates3(gates [3]*messageGateWeights, xs [3]tensor.Array, msgs tensor.Array, eps float32) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) nvfp4GatherMatVecWith(x, w, scales, global, idx tensor.Array, groupSize, bits int, mode string, caps []tensor.Array, mix *expertMix) (tensor.Array, tensor.Array) {
	return nil, nil
}

func (m *Model) routerNorm(w, x, normWeight tensor.Array, eps float32) (logits, normed tensor.Array, err error) {
	return nil, nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

var decodeAttnKernel = false

func (m *Model) decodeAttention(q, kBuf, vBuf, sinks, rel, relScale, tau, relProj, relProjRows, idx, inRange, band, gate tensor.Array, threshold float32) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) project(l *llm.Linear, x tensor.Array) (tensor.Array, error) {
	return l.Forward(x, m.b, m.s)
}

func (m *Model) vocabLogits(h tensor.Array) (tensor.Array, error) {
	return m.logitsW.Logits(h, m.b, m.s)
}

func (m *Model) fusedExpertRouting(logits, bias tensor.Array, topK int, routeScale float32) (tensor.Array, tensor.Array, error) {
	return nil, nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) fusedL2Clip(x, scale tensor.Array, threshold, tau float32, outShape []int) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) fusedRMSRows(x tensor.Array, eps float32, dt tensor.Dtype, outShape []int) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) fusedSwiglu(gu tensor.Array, gateCap, upCap float32) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) fusedL2ClipTau(x, scale, tau tensor.Array, threshold float32, outShape []int) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) fusedMatVec(w, x tensor.Array, outShape []int) tensor.Array {
	return nil
}

func (m *Model) convStep(x, weight, state, res tensor.Array, kernel int, outShape []int) (tensor.Array, tensor.Array, error) {
	return nil, nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) convStepOut(x, weight, state, res tensor.Array, kernel int, dt tensor.Dtype, outShape []int) (tensor.Array, tensor.Array, error) {
	return nil, nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) dynConvStep(x, stat, dyn, state tensor.Array, kernel, heads int, outShape []int) (tensor.Array, tensor.Array, error) {
	return nil, nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) messageNorm(x, msg tensor.Array, eps float32) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) convStepMix(xs, mixW, weight, state, res tensor.Array, kernel int, dt tensor.Dtype) (tensor.Array, tensor.Array, error) {
	return nil, nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) relBias(rel, scale, tau, proj, idx, inRange, band tensor.Array, threshold float32) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) fusedMessageGate(g *messageGateWeights, x, msg tensor.Array, eps float32) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) messageGateForward(g *messageGateWeights, cat, x, msg tensor.Array) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) fusedL2ClipTau(x, scale, tau tensor.Array, threshold float32, outShape []int) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) fusedMatVec(w, x tensor.Array, outShape []int) tensor.Array {
	return nil
}

func (m *Model) convStep(x, weight, state, res tensor.Array, kernel int, outShape []int) (tensor.Array, tensor.Array, error) {
	return nil, nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) convStepOut(x, weight, state, res tensor.Array, kernel int, dt tensor.Dtype, outShape []int) (tensor.Array, tensor.Array, error) {
	return nil, nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) dynConvStep(x, stat, dyn, state tensor.Array, kernel, heads int, outShape []int) (tensor.Array, tensor.Array, error) {
	return nil, nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) messageNorm(x, msg tensor.Array, eps float32) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) messageGateForward(g *messageGateWeights, cat, x, msg tensor.Array) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) fusedRelativeAttention(q, k, v, rel, sinks tensor.Array, leading, window int) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

const (
	sortedGemmSwiglu = iota + 1
	sortedGemmWeighted
)

func sortedGemmFits(e *expertWeight) bool { return false }

func (m *Model) sortedExpertTiles(experts tensor.Array, numExperts int) (tensor.Array, int, error) {
	return nil, 0, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) sortedExpertMatMul(x, rowSrc tensor.Array, p int, e *expertWeight, tiles tensor.Array, maxTiles, epi int, rowWeight, rowDest tensor.Array) (tensor.Array, error) {
	return nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) convPrefill(x, weight, state, res tensor.Array, dt tensor.Dtype) (tensor.Array, tensor.Array, error) {
	return nil, nil, fmt.Errorf("inkling2: fused kernels need the Metal backend")
}

func (m *Model) projectDense(l *llm.Linear, x tensor.Array) (tensor.Array, error) {
	return nil, nil
}
