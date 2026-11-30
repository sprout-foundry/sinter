//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package lfm3

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/llm/vision"
	"github.com/sprout-foundry/sinter/tensor"
)

// visionTower is the LFM3-VL vision encoder: a linear patchifier followed
// by a Liquid-hybrid stack of gated depthwise 2-D convolutions and
// bidirectional grouped-query attention with 2-D rotary embeddings, over
// the patch grid of one frame. The projector normalizes each token, merges
// every merge×merge block into one row, and maps it to the text hidden
// size. The checkpoint keeps all of it in bf16, outside the quantization.
type visionTower struct {
	cfg     visionConfig
	merge   int
	headDim int

	patchifier    *llm.Linear // [hidden, temporal*patch*patch*channels]
	embeddingNorm tensor.Array
	layers        []visionLayer
	ropeFreqs     []float32 // inv_freq, headDim/4 entries

	projLN, projLNB tensor.Array
	proj1, proj2    *llm.Linear
}

type visionLayer struct {
	operatorNorm tensor.Array
	ffnNorm      tensor.Array
	w1, w3, w2   *llm.Linear

	// conv layers
	inProj  *llm.Linear  // [3*hidden, hidden]
	spatial tensor.Array // [hidden, k, k, 1], depthwise (NHWC)
	outProj *llm.Linear

	// attention layers
	qProj, kProj, vProj, outAttn *llm.Linear
	qNorm, kNorm                 tensor.Array
}

func (v *visionTower) free() {
	freeArr(v.embeddingNorm)
	freeArr(v.projLN)
	freeArr(v.projLNB)
	for i := range v.layers {
		l := &v.layers[i]
		freeArr(l.operatorNorm)
		freeArr(l.ffnNorm)
		freeArr(l.spatial)
		freeArr(l.qNorm)
		freeArr(l.kNorm)
		for _, l := range []*llm.Linear{l.w1, l.w3, l.w2, l.inProj, l.outProj, l.qProj, l.kProj, l.vProj, l.outAttn} {
			if l != nil {
				l.Free()
			}
		}
	}
}

func (m *Model) loadVision(sf *llm.SafetensorsFile, s tensor.Stream) error {
	var vc visionConfig
	if err := json.Unmarshal(*m.cfg.VisionConfig, &vc); err != nil {
		return fmt.Errorf("lfm3: parse vision_config: %w", err)
	}
	if vc.SpatialMergeSize <= 0 || vc.PatchSize <= 0 || vc.NumHiddenLayers == 0 || len(vc.LayerTypes) != vc.NumHiddenLayers {
		return fmt.Errorf("lfm3: vision_config is incomplete")
	}
	v := &visionTower{cfg: vc, merge: vc.SpatialMergeSize}
	v.headDim = vc.HiddenSize / vc.NumAttentionHeads
	m.visionMerge = v.merge
	b := m.backend
	get := func(name string) (tensor.Array, error) { return sf.Get(name, b, s) }
	lin := func(name string) (*llm.Linear, error) { return llm.LoadLinear(sf, name, b, s, nil) }
	var err error

	if v.patchifier, err = lin("vision_tower.patchifier.weight"); err != nil {
		return fmt.Errorf("vision patchifier: %w", err)
	}
	if v.embeddingNorm, err = get("vision_tower.embedding_norm.weight"); err != nil {
		return fmt.Errorf("vision embedding_norm: %w", err)
	}
	v.layers = make([]visionLayer, vc.NumHiddenLayers)
	for i := range v.layers {
		l := &v.layers[i]
		p := fmt.Sprintf("vision_tower.layers.%d", i)
		if l.operatorNorm, err = get(p + ".operator_norm.weight"); err != nil {
			return fmt.Errorf("vision layer %d operator_norm: %w", i, err)
		}
		if l.ffnNorm, err = get(p + ".ffn_norm.weight"); err != nil {
			return fmt.Errorf("vision layer %d ffn_norm: %w", i, err)
		}
		if l.w1, err = lin(p + ".feed_forward.w1.weight"); err != nil {
			return fmt.Errorf("vision layer %d ff w1: %w", i, err)
		}
		if l.w3, err = lin(p + ".feed_forward.w3.weight"); err != nil {
			return fmt.Errorf("vision layer %d ff w3: %w", i, err)
		}
		if l.w2, err = lin(p + ".feed_forward.w2.weight"); err != nil {
			return fmt.Errorf("vision layer %d ff w2: %w", i, err)
		}
		if vc.LayerTypes[i] == "conv" {
			// Stored in MLX's NHWC depthwise layout [C, kH, kW, 1].
			if l.spatial, err = get(p + ".conv.spatial_conv.weight"); err != nil {
				return fmt.Errorf("vision layer %d spatial_conv: %w", i, err)
			}
			if l.inProj, err = lin(p + ".conv.in_proj.weight"); err != nil {
				return fmt.Errorf("vision layer %d conv in_proj: %w", i, err)
			}
			if l.outProj, err = lin(p + ".conv.out_proj.weight"); err != nil {
				return fmt.Errorf("vision layer %d conv out_proj: %w", i, err)
			}
			continue
		}
		if l.qProj, err = lin(p + ".self_attn.q_proj.weight"); err != nil {
			return fmt.Errorf("vision layer %d q_proj: %w", i, err)
		}
		if l.kProj, err = lin(p + ".self_attn.k_proj.weight"); err != nil {
			return fmt.Errorf("vision layer %d k_proj: %w", i, err)
		}
		if l.vProj, err = lin(p + ".self_attn.v_proj.weight"); err != nil {
			return fmt.Errorf("vision layer %d v_proj: %w", i, err)
		}
		if l.outAttn, err = lin(p + ".self_attn.out_proj.weight"); err != nil {
			return fmt.Errorf("vision layer %d out_proj: %w", i, err)
		}
		if l.qNorm, err = get(p + ".self_attn.q_layernorm.weight"); err != nil {
			return fmt.Errorf("vision layer %d q_layernorm: %w", i, err)
		}
		if l.kNorm, err = get(p + ".self_attn.k_layernorm.weight"); err != nil {
			return fmt.Errorf("vision layer %d k_layernorm: %w", i, err)
		}
	}

	// Axial rotary: headDim/4 frequencies, shared by the h and w axes.
	spatial := v.headDim / 2
	v.ropeFreqs = make([]float32, spatial/2)
	for i := range v.ropeFreqs {
		v.ropeFreqs[i] = float32(math.Pow(vc.RopeParameters.RopeTheta, -float64(2*i)/float64(spatial)))
	}

	if v.projLN, err = get("multi_modal_projector.layer_norm.weight"); err != nil {
		return fmt.Errorf("projector layer_norm: %w", err)
	}
	if v.projLNB, err = get("multi_modal_projector.layer_norm.bias"); err != nil {
		return fmt.Errorf("projector layer_norm bias: %w", err)
	}
	if v.proj1, err = llm.LoadLinear(sf, "multi_modal_projector.linear_1.weight", b, s, nil); err != nil {
		return fmt.Errorf("projector linear_1: %w", err)
	}
	if err := v.proj1.SetBias(sf, "multi_modal_projector.linear_1", b, s); err != nil {
		return fmt.Errorf("projector linear_1 bias: %w", err)
	}
	if v.proj2, err = llm.LoadLinear(sf, "multi_modal_projector.linear_2.weight", b, s, nil); err != nil {
		return fmt.Errorf("projector linear_2: %w", err)
	}
	if err := v.proj2.SetBias(sf, "multi_modal_projector.linear_2", b, s); err != nil {
		return fmt.Errorf("projector linear_2 bias: %w", err)
	}
	m.vision = v
	return nil
}

// visionRopeTables builds the [N, headDim] cos and sin tables for one
// frame's patch grid. Each patch row i (merge-block order) sits at grid
// (h, w); its angle vector is [h·inv, w·inv, h·inv, w·inv].
func (v *visionTower) visionRopeTables(gridH, gridW int, b tensor.Backend, s tensor.Stream) (cos, sin tensor.Array, err error) {
	hd := v.headDim
	n := gridH * gridW
	freqs := make([]float32, n*hd)
	nf := len(v.ropeFreqs)
	for i := 0; i < n; i++ {
		h, w := gridPosition(i, gridW, v.merge)
		base := i * hd
		for j := 0; j < nf; j++ {
			inv := v.ropeFreqs[j]
			fh, fw := float32(h)*inv, float32(w)*inv
			// [h-freqs | w-freqs] then duplicated.
			freqs[base+j] = fh
			freqs[base+nf+j] = fw
			freqs[base+hd/2+j] = fh
			freqs[base+hd/2+nf+j] = fw
		}
	}
	cosT, sinT := make([]float32, len(freqs)), make([]float32, len(freqs))
	for i, f := range freqs {
		cosT[i] = float32(math.Cos(float64(f)))
		sinT[i] = float32(math.Sin(float64(f)))
	}
	if cos, err = b.NewArrayFromFloat32(cosT, []int{n, 1, hd}); err != nil {
		return nil, nil, err
	}
	if sin, err = b.NewArrayFromFloat32(sinT, []int{n, 1, hd}); err != nil {
		cos.Free()
		return nil, nil, err
	}
	return cos, sin, nil
}

// gridPosition maps a merge-block-ordered patch index to its (row, col) in
// the full patch grid.
func gridPosition(i, gridW, merge int) (row, col int) {
	blocksW := gridW / merge
	row = i/(merge*merge*blocksW)*merge + (i/merge)%merge
	col = (i/(merge*merge))%blocksW*merge + i%merge
	return row, col
}

// encodeImages runs the tower and projector over each image and returns
// the merged features concatenated in prompt order as [1, tokens, textHidden].
func (m *Model) encodeImages(pixels []*vision.Pixels) (tensor.Array, error) {
	b, s := m.backend, m.stream
	v := m.vision
	parts := make([]tensor.Array, 0, len(pixels))
	for i, px := range pixels {
		if px == nil || len(px.Data) == 0 {
			return nil, fmt.Errorf("lfm3: image %d has no pixels", i)
		}
		gridH, gridW := px.GridTHW[1], px.GridTHW[2]
		rowLen := v.cfg.InChannels * v.cfg.TemporalPatchSize * v.cfg.PatchSize * v.cfg.PatchSize
		n := gridH * gridW
		if len(px.Data) != n*rowLen {
			return nil, fmt.Errorf("lfm3: image %d has %d values, want %d", i, len(px.Data), n*rowLen)
		}
		patches, err := b.NewArrayFromFloat32(px.Data, []int{n, rowLen})
		if err != nil {
			return nil, err
		}
		feat, err := m.visionForward(patches, gridH, gridW)
		patches.Free()
		if err != nil {
			return nil, fmt.Errorf("lfm3: image %d: %w", i, err)
		}
		defer feat.Free()
		feat3, err := b.Reshape(feat, []int{1, feat.Shape()[0], feat.Shape()[1]}, s)
		if err != nil {
			return nil, err
		}
		defer feat3.Free()
		parts = append(parts, b.RetainArray(feat3))
	}
	if len(parts) == 1 {
		defer parts[0].Free()
		return b.RetainArray(parts[0]), nil
	}
	out, err := b.ConcatenateAxis(parts, 1, s)
	for _, p := range parts {
		p.Free()
	}
	if err != nil {
		return nil, fmt.Errorf("lfm3: concatenate image features: %w", err)
	}
	return out, nil
}

// visionForward runs one image through the tower and projector. patches is
// [numPatches, rowLen] in the preprocessor's merge-block order; returns
// [numBlocks, textHidden].
func (m *Model) visionForward(patches tensor.Array, gridH, gridW int) (tensor.Array, error) {
	b, s := m.backend, m.stream
	v := m.vision
	hidden := v.cfg.HiddenSize
	dtype := v.embeddingNorm.Dtype()

	// The tower runs in its checkpoint dtype; the preprocessor hands over
	// fp32 patches.
	patches, err := b.AsType(patches, dtype, s)
	if err != nil {
		return nil, fmt.Errorf("vision patch cast: %w", err)
	}
	defer patches.Free()

	h, err := v.patchifier.Forward(patches, b, s)
	if err != nil {
		return nil, fmt.Errorf("vision patchifier: %w", err)
	}
	defer h.Free()
	h, err = m.visionRMSNorm(h, v.embeddingNorm)
	if err != nil {
		return nil, fmt.Errorf("vision embedding norm: %w", err)
	}
	defer h.Free()

	cos, sin, err := v.visionRopeTables(gridH, gridW, b, s)
	if err != nil {
		return nil, err
	}
	defer cos.Free()
	defer sin.Free()

	for i := range v.layers {
		out, err := m.visionLayer(i, h, gridH, gridW, cos, sin)
		if err != nil {
			return nil, fmt.Errorf("vision layer %d: %w", i, err)
		}
		h.Free()
		h = out
	}

	// Projector: LayerNorm per token, then fold each merge×merge block into
	// one row and map it to the text hidden size. The biased linears
	// broadcast a [1, 1, out] bias, so the input carries a leading batch.
	normed, err := b.LayerNorm(h, v.projLN, v.projLNB, float32(m.cfg.ProjectorLNEps), s)
	if err != nil {
		return nil, fmt.Errorf("projector layer norm: %w", err)
	}
	defer normed.Free()
	groups := h.Shape()[0] / (v.merge * v.merge)
	merged, err := b.Reshape(normed, []int{1, groups, v.merge * v.merge * hidden}, s)
	if err != nil {
		return nil, err
	}
	defer merged.Free()
	h1, err := v.proj1.Forward(merged, b, s)
	if err != nil {
		return nil, fmt.Errorf("projector linear_1: %w", err)
	}
	defer h1.Free()
	act, err := b.GELU(h1, false, s)
	if err != nil {
		return nil, fmt.Errorf("projector gelu: %w", err)
	}
	defer act.Free()
	out, err := v.proj2.Forward(act, b, s)
	if err != nil {
		return nil, fmt.Errorf("projector linear_2: %w", err)
	}
	defer out.Free()
	return b.Reshape(out, []int{groups, m.cfg.HiddenSize}, s)
}

// visionRMSNorm is the tower's RMSNorm, at the tower's epsilon.
func (m *Model) visionRMSNorm(x, weight tensor.Array) (tensor.Array, error) {
	return llm.RMSNorm(x, weight, float32(m.vision.cfg.NormEPS), m.backend, m.stream)
}

func (m *Model) visionLayer(i int, x tensor.Array, gridH, gridW int, cos, sin tensor.Array) (tensor.Array, error) {
	b, s := m.backend, m.stream
	v := m.vision
	l := &v.layers[i]

	normed, err := m.visionRMSNorm(x, l.operatorNorm)
	if err != nil {
		return nil, err
	}
	defer normed.Free()

	var block tensor.Array
	if v.cfg.LayerTypes[i] == "conv" {
		block, err = m.visionConv(l, normed, gridH, gridW)
	} else {
		block, err = m.visionAttention(l, normed, cos, sin)
	}
	if err != nil {
		return nil, err
	}
	defer block.Free()
	h, err := b.Add(x, block, s)
	if err != nil {
		return nil, err
	}
	defer h.Free()

	ffNormed, err := m.visionRMSNorm(h, l.ffnNorm)
	if err != nil {
		return nil, err
	}
	defer ffNormed.Free()
	gate, err := l.w1.Forward(ffNormed, b, s)
	if err != nil {
		return nil, err
	}
	defer gate.Free()
	up, err := l.w3.Forward(ffNormed, b, s)
	if err != nil {
		return nil, err
	}
	defer up.Free()
	gated, err := llm.SwiGLU(up, gate, b, s)
	if err != nil {
		return nil, err
	}
	defer gated.Free()
	ff, err := l.w2.Forward(gated, b, s)
	if err != nil {
		return nil, err
	}
	defer ff.Free()
	return b.Add(h, ff, s)
}

// visionConv is the gated depthwise 2-D convolution over the frame's patch
// grid. Patches arrive in merge-block order; they are rastered to
// [1, H, W, C], convolved with zero padding k/2, and read back in the same
// block order.
func (m *Model) visionConv(l *visionLayer, x tensor.Array, gridH, gridW int) (tensor.Array, error) {
	b, s := m.backend, m.stream
	v := m.vision
	hidden := v.cfg.HiddenSize
	mg := v.merge

	proj, err := l.inProj.Forward(x, b, s)
	if err != nil {
		return nil, err
	}
	defer proj.Free()
	n := x.Shape()[0]
	col := func(from, to int) (tensor.Array, error) {
		return b.Slice(proj, []int{0, from}, []int{n, to}, []int{1, 1}, s)
	}
	bPart, err := col(0, hidden)
	if err != nil {
		return nil, err
	}
	defer bPart.Free()
	cPart, err := col(hidden, 2*hidden)
	if err != nil {
		return nil, err
	}
	defer cPart.Free()
	xPart, err := col(2*hidden, 3*hidden)
	if err != nil {
		return nil, err
	}
	defer xPart.Free()
	gated, err := b.Multiply(bPart, xPart, s) // [N, hidden]
	if err != nil {
		return nil, err
	}
	defer gated.Free()

	// Block order is (block row, block col, dy, dx); raster is (row, col)
	// = (block row, dy, block col, dx).
	// [N, C] -> [H/m, W/m, m, m, C] -> [H/m, m, W/m, m, C] -> [1, H, W, C]
	grid, err := b.Reshape(gated, []int{gridH / mg, gridW / mg, mg, mg, hidden}, s)
	if err != nil {
		return nil, err
	}
	defer grid.Free()
	grid, err = b.TransposeAxes(grid, []int{0, 2, 1, 3, 4}, s)
	if err != nil {
		return nil, err
	}
	defer grid.Free()
	grid, err = b.Reshape(grid, []int{1, gridH, gridW, hidden}, s)
	if err != nil {
		return nil, err
	}
	defer grid.Free()

	k := v.cfg.ConvKernelSize
	conv, err := b.Conv2D(grid, l.spatial, 1, k/2, 1, hidden, s)
	if err != nil {
		return nil, fmt.Errorf("vision conv2d: %w", err)
	}
	defer conv.Free()

	// [1, H, W, C] -> [H/m, m, W/m, m, C] -> [H/m, W/m, m, m, C] -> [N, C]
	back, err := b.Reshape(conv, []int{gridH / mg, mg, gridW / mg, mg, hidden}, s)
	if err != nil {
		return nil, err
	}
	defer back.Free()
	back, err = b.TransposeAxes(back, []int{0, 2, 1, 3, 4}, s)
	if err != nil {
		return nil, err
	}
	defer back.Free()
	back, err = b.Reshape(back, []int{gridH * gridW, hidden}, s)
	if err != nil {
		return nil, err
	}
	defer back.Free()

	out, err := b.Multiply(cPart, back, s)
	if err != nil {
		return nil, err
	}
	defer out.Free()
	return l.outProj.Forward(out, b, s)
}

// visionAttention is bidirectional GQA over one frame with the 2-D rotary
// applied in fp32 and RMSNorm on the query and key heads.
func (m *Model) visionAttention(l *visionLayer, x tensor.Array, cos, sin tensor.Array) (tensor.Array, error) {
	b, s := m.backend, m.stream
	v := m.vision
	n := x.Shape()[0]
	hd := v.headDim
	heads, kvHeads := v.cfg.NumAttentionHeads, v.cfg.NumKeyValueHeads

	q2d, err := l.qProj.Forward(x, b, s)
	if err != nil {
		return nil, err
	}
	defer q2d.Free()
	k2d, err := l.kProj.Forward(x, b, s)
	if err != nil {
		return nil, err
	}
	defer k2d.Free()
	v2d, err := l.vProj.Forward(x, b, s)
	if err != nil {
		return nil, err
	}
	defer v2d.Free()

	q, err := b.Reshape(q2d, []int{n, heads, hd}, s)
	if err != nil {
		return nil, err
	}
	defer q.Free()
	q, err = m.visionRMSNorm(q, l.qNorm)
	if err != nil {
		return nil, err
	}
	defer q.Free()
	k, err := b.Reshape(k2d, []int{n, kvHeads, hd}, s)
	if err != nil {
		return nil, err
	}
	defer k.Free()
	k, err = m.visionRMSNorm(k, l.kNorm)
	if err != nil {
		return nil, err
	}
	defer k.Free()
	vv, err := b.Reshape(v2d, []int{n, kvHeads, hd}, s)
	if err != nil {
		return nil, err
	}
	defer vv.Free()

	q, err = visionRotate(q, cos, sin, b, s)
	if err != nil {
		return nil, err
	}
	defer q.Free()
	k, err = visionRotate(k, cos, sin, b, s)
	if err != nil {
		return nil, err
	}
	defer k.Free()

	// [N, H, D] -> [1, H, N, D]
	headify := func(t tensor.Array) (tensor.Array, error) {
		tt, err := b.TransposeAxes(t, []int{1, 0, 2}, s)
		if err != nil {
			return nil, err
		}
		defer tt.Free()
		return b.Reshape(tt, []int{1, tt.Shape()[0], n, hd}, s)
	}
	q4, err := headify(q)
	if err != nil {
		return nil, err
	}
	defer q4.Free()
	k4, err := headify(k)
	if err != nil {
		return nil, err
	}
	defer k4.Free()
	v4, err := headify(vv)
	if err != nil {
		return nil, err
	}
	defer v4.Free()

	scale := float32(1 / math.Sqrt(float64(hd)))
	ctx, err := b.FastScaledDotProductAttention(q4, k4, v4, scale, "", nil, nil, s)
	if err != nil {
		return nil, fmt.Errorf("vision sdpa: %w", err)
	}
	defer ctx.Free()
	ctxT, err := b.TransposeAxes(ctx, []int{0, 2, 1, 3}, s)
	if err != nil {
		return nil, err
	}
	defer ctxT.Free()
	ctxFlat, err := b.Reshape(ctxT, []int{n, heads * hd}, s)
	if err != nil {
		return nil, err
	}
	defer ctxFlat.Free()
	return l.outAttn.Forward(ctxFlat, b, s)
}

// visionRotate applies the 2-D rotary in fp32: cos/sin are [N, 1, D], the
// rotation pairs each dim with the one half the head later.
func visionRotate(x, cos, sin tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	f, err := b.AsType(x, tensor.Float32, s)
	if err != nil {
		return nil, err
	}
	defer f.Free()
	hd := x.Shape()[2]
	halves, err := b.SplitAxis(f, []int{hd / 2}, 2, s)
	if err != nil {
		return nil, err
	}
	for _, h := range halves {
		defer h.Free()
	}
	neg, err := b.Negative(halves[1], s)
	if err != nil {
		return nil, err
	}
	defer neg.Free()
	rotated, err := b.ConcatenateAxis([]tensor.Array{neg, halves[0]}, 2, s)
	if err != nil {
		return nil, err
	}
	defer rotated.Free()
	a, err := b.Multiply(f, cos, s)
	if err != nil {
		return nil, err
	}
	defer a.Free()
	c, err := b.Multiply(rotated, sin, s)
	if err != nil {
		return nil, err
	}
	defer c.Free()
	out, err := b.Add(a, c, s)
	if err != nil {
		return nil, err
	}
	defer out.Free()
	return b.AsType(out, x.Dtype(), s)
}
