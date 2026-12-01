//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// visionTower is the reference's VisionModel (mlx_lm.models.inkling2.vision):
// a plain ViT whose patch order groups merge blocks in raster order, with
// bilinearly interpolated 2-D position embeddings, per-pair rotary
// embeddings on q and k, and a two-layer merger into the text hidden size.
// The checkpoint keeps the tower in bf16; it is excluded from quantization.
type visionTower struct {
	mergeSize, gridSize, patchSize, numChannels int
	hidden, heads, headDim                      int
	eps                                         float32

	patchEmbed *llm.Linear // [hidden, patch*patch*channels], no bias
	posEmbed   tensor.Array
	clsEmbed   tensor.Array
	clsPos     tensor.Array
	preNorm    tensor.Array
	preNormB   tensor.Array

	layers      []visionLayer
	ropeInvFreq tensor.Array

	merger1 *llm.Linear // [projHidden, merge*merge*hidden], no bias
	merger2 *llm.Linear // [textHidden, projHidden], no bias
}

type visionLayer struct {
	lnBefore, lnBeforeB tensor.Array
	lnAfter, lnAfterB   tensor.Array
	qProj, kProj        *llm.Linear
	vProj, outProj      *llm.Linear
	fc1, fc2            *llm.Linear
	lambda1, lambda2    tensor.Array
}

func (v *visionTower) free() {
	freeArr(v.posEmbed)
	freeArr(v.clsEmbed)
	freeArr(v.clsPos)
	freeArr(v.preNorm)
	freeArr(v.preNormB)
	for i := range v.layers {
		l := &v.layers[i]
		freeArr(l.lnBefore)
		freeArr(l.lnBeforeB)
		freeArr(l.lnAfter)
		freeArr(l.lnAfterB)
		freeArr(l.lambda1)
		freeArr(l.lambda2)
	}
}

// loadVisionTower builds the tower from the checkpoint's vision_tower keys.
// All weights are plain bf16; the projections carry biases.
func loadVisionTower(sf *llm.SafetensorsFile, cfg *Config, b tensor.Backend, s tensor.Stream) (*visionTower, error) {
	vc := cfg.Vision
	if vc == nil {
		return nil, fmt.Errorf("inkling2: config has no vision_config")
	}
	v := &visionTower{
		mergeSize:   vc.MergeSize,
		gridSize:    vc.PosembGridSize,
		patchSize:   vc.PatchSize,
		numChannels: vc.NumChannels,
		hidden:      vc.HiddenSize,
		heads:       vc.NumHeads,
		eps:         float32(vc.LayerNormEps),
	}
	v.headDim = v.hidden / v.heads
	get := func(name string) (tensor.Array, error) { return sf.Get(name, b, s) }
	var err error
	if v.patchEmbed, err = llm.LoadLinear(sf, "model.vision_tower.embeddings.patch_embedding.weight", b, s, nil); err != nil {
		return nil, fmt.Errorf("vision patch_embedding: %w", err)
	}
	if v.posEmbed, err = get("model.vision_tower.embeddings.position_embedding.weight"); err != nil {
		return nil, fmt.Errorf("vision position_embedding: %w", err)
	}
	if v.clsEmbed, err = get("model.vision_tower.embeddings.class_embedding"); err != nil {
		return nil, fmt.Errorf("vision class_embedding: %w", err)
	}
	if v.clsPos, err = get("model.vision_tower.embeddings.cls_position_embedding"); err != nil {
		return nil, fmt.Errorf("vision cls_position_embedding: %w", err)
	}
	if v.preNorm, err = get("model.vision_tower.pre_layernorm.weight"); err != nil {
		return nil, fmt.Errorf("vision pre_layernorm: %w", err)
	}
	if v.preNormB, err = get("model.vision_tower.pre_layernorm.bias"); err != nil {
		return nil, fmt.Errorf("vision pre_layernorm bias: %w", err)
	}
	v.layers = make([]visionLayer, vc.NumLayers)
	for i := range v.layers {
		l := &v.layers[i]
		ap := fmt.Sprintf("model.vision_tower.layers.%d", i)
		if l.lnBefore, err = get(ap + ".layernorm_before.weight"); err != nil {
			return nil, fmt.Errorf("vision layer %d ln before: %w", i, err)
		}
		if l.lnBeforeB, err = get(ap + ".layernorm_before.bias"); err != nil {
			return nil, fmt.Errorf("vision layer %d ln before bias: %w", i, err)
		}
		if l.lnAfter, err = get(ap + ".layernorm_after.weight"); err != nil {
			return nil, fmt.Errorf("vision layer %d ln after: %w", i, err)
		}
		if l.lnAfterB, err = get(ap + ".layernorm_after.bias"); err != nil {
			return nil, fmt.Errorf("vision layer %d ln after bias: %w", i, err)
		}
		if l.qProj, err = llm.LoadLinear(sf, ap+".self_attn.q_proj.weight", b, s, nil); err != nil {
			return nil, fmt.Errorf("vision layer %d q_proj: %w", i, err)
		}
		if err := l.qProj.SetBias(sf, ap+".self_attn.q_proj", b, s); err != nil {
			return nil, fmt.Errorf("vision layer %d q_proj bias: %w", i, err)
		}
		if l.kProj, err = llm.LoadLinear(sf, ap+".self_attn.k_proj.weight", b, s, nil); err != nil {
			return nil, fmt.Errorf("vision layer %d k_proj: %w", i, err)
		}
		if err := l.kProj.SetBias(sf, ap+".self_attn.k_proj", b, s); err != nil {
			return nil, fmt.Errorf("vision layer %d k_proj bias: %w", i, err)
		}
		if l.vProj, err = llm.LoadLinear(sf, ap+".self_attn.v_proj.weight", b, s, nil); err != nil {
			return nil, fmt.Errorf("vision layer %d v_proj: %w", i, err)
		}
		if err := l.vProj.SetBias(sf, ap+".self_attn.v_proj", b, s); err != nil {
			return nil, fmt.Errorf("vision layer %d v_proj bias: %w", i, err)
		}
		if l.outProj, err = llm.LoadLinear(sf, ap+".self_attn.out_proj.weight", b, s, nil); err != nil {
			return nil, fmt.Errorf("vision layer %d out_proj: %w", i, err)
		}
		if err := l.outProj.SetBias(sf, ap+".self_attn.out_proj", b, s); err != nil {
			return nil, fmt.Errorf("vision layer %d out_proj bias: %w", i, err)
		}
		if l.fc1, err = llm.LoadLinear(sf, ap+".mlp.fc1.weight", b, s, nil); err != nil {
			return nil, fmt.Errorf("vision layer %d fc1: %w", i, err)
		}
		if err := l.fc1.SetBias(sf, ap+".mlp.fc1", b, s); err != nil {
			return nil, fmt.Errorf("vision layer %d fc1 bias: %w", i, err)
		}
		if l.fc2, err = llm.LoadLinear(sf, ap+".mlp.fc2.weight", b, s, nil); err != nil {
			return nil, fmt.Errorf("vision layer %d fc2: %w", i, err)
		}
		if err := l.fc2.SetBias(sf, ap+".mlp.fc2", b, s); err != nil {
			return nil, fmt.Errorf("vision layer %d fc2 bias: %w", i, err)
		}
		if l.lambda1, err = get(ap + ".lambda_1"); err != nil {
			return nil, fmt.Errorf("vision layer %d lambda_1: %w", i, err)
		}
		if l.lambda2, err = get(ap + ".lambda_2"); err != nil {
			return nil, fmt.Errorf("vision layer %d lambda_2: %w", i, err)
		}
	}
	if v.ropeInvFreq, err = towerRopeInvFreq(v.headDim, b, s); err != nil {
		return nil, err
	}
	if v.merger1, err = llm.LoadLinear(sf, "model.vision_tower.merger.linear_1.weight", b, s, nil); err != nil {
		return nil, fmt.Errorf("vision merger linear_1: %w", err)
	}
	if v.merger2, err = llm.LoadLinear(sf, "model.vision_tower.merger.linear_2.weight", b, s, nil); err != nil {
		return nil, fmt.Errorf("vision merger linear_2: %w", err)
	}
	return v, nil
}

// towerRopeInvFreq is 1/theta^(2i/dims) for the rotary's dims/2 frequencies,
// a constant of the tower.
func towerRopeInvFreq(headDim int, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	dims := headDim / 2
	vals := make([]float32, dims/2)
	for i := range vals {
		vals[i] = float32(1.0 / math.Pow(10000.0, float64(2*i)/float64(dims)))
	}
	return b.NewArrayFromFloat32(vals, []int{1, len(vals)})
}

// gridPositions is _grid_positions: each merge-block-ordered patch row's
// position in the full patch grid.
func gridPositions(i, gridW, merge int) (row, col int) {
	blocksW := gridW / merge
	row = i/(merge*merge*blocksW)*merge + (i/merge)%merge
	col = (i/(merge*merge))%blocksW*merge + i%merge
	return row, col
}

// bilinearTaps is _bilinear_taps: the two source rows/columns an index
// interpolates between and their weights.
func bilinearTaps(index, size, side int) (taps [2]int, weights [2]float32) {
	src := (float32(index)+0.5)*float32(side)/float32(size) - 0.5
	base := int(math.Floor(float64(src)))
	for k := 0; k < 2; k++ {
		t := float32(base + k)
		w := 1 - float32(math.Abs(float64(src-t)))
		if w < 0 {
			w = 0
		}
		taps[k] = base + k
		weights[k] = w
		if taps[k] < 0 {
			taps[k] = 0
		}
		if taps[k] > side-1 {
			taps[k] = side - 1
		}
	}
	return taps, weights
}

// visionEmbeddings is VisionEmbeddings: the patch projection plus the
// bilinearly interpolated 2-D position embeddings and the class row.
// Returns [1, numPatches+1, hidden].
func (m *Model) visionEmbeddings(v *visionTower, patches tensor.Array, gridH, gridW int) (tensor.Array, error) {
	b, s := m.b, m.s
	n := patches.Shape()[0]
	merge := v.mergeSize
	hidden := v.hidden

	embedded, err := v.patchEmbed.Forward(patches, b, s)
	if err != nil {
		return nil, fmt.Errorf("vision patch embed: %w", err)
	}
	defer embedded.Free()

	// Position interpolation on the host: the index and weight tables are
	// tiny, and the fp32 arithmetic must match the reference's exactly.
	posF, err := b.AsType(v.posEmbed, tensor.Float32, s)
	if err != nil {
		return nil, fmt.Errorf("vision pos embed cast: %w", err)
	}
	defer posF.Free()
	pos, err := posF.Float32Data()
	if err != nil {
		return nil, fmt.Errorf("vision pos embed read: %w", err)
	}
	side := v.gridSize
	sums := make([]float32, n*hidden)
	for i := 0; i < n; i++ {
		row, col := gridPositions(i, gridW, merge)
		rowTaps, rowW := bilinearTaps(row, gridH, side)
		colTaps, colW := bilinearTaps(col, gridW, side)
		for ri, rt := range rowTaps {
			for ci, ct := range colTaps {
				w := rowW[ri] * colW[ci]
				src := (rt*side + ct) * hidden
				for d := 0; d < hidden; d++ {
					sums[i*hidden+d] += pos[src+d] * w
				}
			}
		}
	}
	// Cast the fp32 sum to bf16 and add in bf16 like the reference.
	posSum, err := b.NewArrayFromFloat32(sums, []int{1, n, hidden})
	if err != nil {
		return nil, err
	}
	defer posSum.Free()
	posSumB, err := b.AsType(posSum, embedded.Dtype(), s)
	if err != nil {
		return nil, err
	}
	defer posSumB.Free()
	embedded3, err := b.Reshape(embedded, []int{1, n, hidden}, s)
	if err != nil {
		return nil, err
	}
	defer embedded3.Free()
	withPos, err := b.Add(embedded3, posSumB, s)
	if err != nil {
		return nil, fmt.Errorf("vision pos add: %w", err)
	}
	defer withPos.Free()

	// The class row: class_embedding + cls_position_embedding, prepended.
	cls, err := b.Add(v.clsEmbed, v.clsPos, s)
	if err != nil {
		return nil, fmt.Errorf("vision cls: %w", err)
	}
	defer cls.Free()
	cls3, err := b.Reshape(cls, []int{1, 1, hidden}, s)
	if err != nil {
		return nil, err
	}
	defer cls3.Free()
	return b.ConcatenateAxis([]tensor.Array{cls3, withPos}, 1, s)
}

// visionForward runs the tower on one image. patches is [numPatches,
// patch*patch*channels] float32 in the preprocessor's row order; gridH and
// gridW are the patch-grid dimensions (patchSize pixels each). Returns
// [numBlocks, textHidden] merged features in bf16.
func (m *Model) visionForward(v *visionTower, patches tensor.Array, gridH, gridW int) (tensor.Array, error) {
	b, s := m.b, m.s
	// The tower runs in its checkpoint dtype; the preprocessor hands over
	// fp32 patches, so cast once at the entry like the reference's
	// patches.astype(dtype).
	patches, err := b.AsType(patches, v.patchEmbed.WT().Dtype(), s)
	if err != nil {
		return nil, fmt.Errorf("vision patch cast: %w", err)
	}
	defer patches.Free()
	n := patches.Shape()[0]
	merge := v.mergeSize
	hidden := v.hidden

	hiddenStates, err := m.visionEmbeddings(v, patches, gridH, gridW)
	if err != nil {
		return nil, err
	}
	defer hiddenStates.Free()

	hiddenStates, err = b.LayerNorm(hiddenStates, v.preNorm, v.preNormB, v.eps, s)
	if err != nil {
		return nil, fmt.Errorf("vision pre layernorm: %w", err)
	}
	defer hiddenStates.Free()

	// Rotary tables: row and col are the patch positions shifted by one,
	// with the class row at zero. Computed on the host into [T, 1, D]
	// fp32 tables.
	tokens := n + 1
	rotRow := make([]float32, tokens)
	rotCol := make([]float32, tokens)
	for i := 0; i < n; i++ {
		row, col := gridPositions(i, gridW, merge)
		rotRow[i+1] = float32(row + 1)
		rotCol[i+1] = float32(col + 1)
	}
	dims := v.headDim / 2
	freqs := make([]float32, tokens*v.headDim)
	for t := 0; t < tokens; t++ {
		// The reference concatenates the column and row frequencies and
		// repeats the whole vector element-wise: [w0 w0 w1 w1 ... h0 h0 ...].
		// dims here is the number of unique frequencies (headDim/4): the
		// column half and the row half each occupy headDim/2 slots, every
		// frequency doubled.
		for j := 0; j < dims/2; j++ {
			inv := towerInvFreq(v.headDim, j)
			base := t * v.headDim
			fw := float32(rotCol[t]) * inv
			fh := float32(rotRow[t]) * inv
			freqs[base+2*j] = fw
			freqs[base+2*j+1] = fw
			freqs[base+v.headDim/2+2*j] = fh
			freqs[base+v.headDim/2+2*j+1] = fh
		}
	}
	cosT := make([]float32, len(freqs))
	sinT := make([]float32, len(freqs))
	for i, f := range freqs {
		cosT[i] = float32(math.Cos(float64(f)))
		sinT[i] = float32(math.Sin(float64(f)))
	}
	cosA, err := b.NewArrayFromFloat32(cosT, []int{tokens, 1, v.headDim})
	if err != nil {
		return nil, err
	}
	defer cosA.Free()
	sinA, err := b.NewArrayFromFloat32(sinT, []int{tokens, 1, v.headDim})
	if err != nil {
		return nil, err
	}
	defer sinA.Free()

	for i := range v.layers {
		l := &v.layers[i]
		visCurLayer = i
		defer func() { visCurLayer = -1 }()
		normed, err := b.LayerNorm(hiddenStates, l.lnBefore, l.lnBeforeB, v.eps, s)
		if err != nil {
			return nil, fmt.Errorf("vision layer %d ln before: %w", i, err)
		}
		defer normed.Free()

		if i == visStageLayer && visStageHook != nil {
			visStageHook("l0_ln", normed)
		}
		residual := hiddenStates
		attnOut, err := m.visionAttention(v, l, normed, cosA, sinA, tokens)
		if err != nil {
			return nil, fmt.Errorf("vision layer %d attention: %w", i, err)
		}
		defer attnOut.Free()
		if i == visStageLayer && visStageHook != nil {
			visStageHook("l0_attproj", attnOut)
		}
		scaled, err := b.Multiply(attnOut, l.lambda1, s)
		if err != nil {
			return nil, err
		}
		defer scaled.Free()
		hiddenStates, err = b.Add(residual, scaled, s)
		if err != nil {
			return nil, err
		}
		defer hiddenStates.Free()
		if i == visStageLayer && visStageHook != nil {
			visStageHook("l0_h2", hiddenStates)
		}

		residual = hiddenStates
		normed2, err := b.LayerNorm(hiddenStates, l.lnAfter, l.lnAfterB, v.eps, s)
		if err != nil {
			return nil, fmt.Errorf("vision layer %d ln after: %w", i, err)
		}
		defer normed2.Free()
		fc1, err := l.fc1.Forward(normed2, b, s)
		if err != nil {
			return nil, fmt.Errorf("vision layer %d fc1: %w", i, err)
		}
		defer fc1.Free()
		act, err := preciseGelu(m, fc1)
		if err != nil {
			return nil, err
		}
		defer act.Free()
		fc2, err := l.fc2.Forward(act, b, s)
		if err != nil {
			return nil, fmt.Errorf("vision layer %d fc2: %w", i, err)
		}
		defer fc2.Free()
		if i == visStageLayer && visStageHook != nil {
			visStageHook("l0_mlp", fc2)
		}
		scaled2, err := b.Multiply(fc2, l.lambda2, s)
		if err != nil {
			return nil, err
		}
		defer scaled2.Free()
		hiddenStates, err = b.Add(residual, scaled2, s)
		if err != nil {
			return nil, err
		}
		defer hiddenStates.Free()
		if visionLayerHook != nil {
			visionLayerHook(i, hiddenStates)
		}
	}

	// Drop the class row and fold each 2x2 patch group into one merger row.
	patchRows, err := m.b.Slice(hiddenStates, []int{0, 1, 0}, []int{1, tokens, hidden}, []int{1, 1, 1}, s)
	if err != nil {
		return nil, err
	}
	defer patchRows.Free()
	groups := n / (merge * merge)
	merged, err := b.Reshape(patchRows, []int{1, groups, merge * merge * hidden}, s)
	if err != nil {
		return nil, err
	}
	defer merged.Free()

	h1, err := v.merger1.Forward(merged, b, s)
	if err != nil {
		return nil, fmt.Errorf("vision merger 1: %w", err)
	}
	defer h1.Free()
	act, err := preciseGelu(m, h1)
	if err != nil {
		return nil, err
	}
	defer act.Free()
	out, err := v.merger2.Forward(act, b, s)
	if err != nil {
		return nil, fmt.Errorf("vision merger 2: %w", err)
	}
	return out, nil
}

// visStageHook, when set, observes named intermediate arrays in layer 0
// during visionForward (test instrumentation): l0_ln, l0_q, l0_k, l0_v,
// l0_attproj, l0_h2, l0_mlp, l0_ctx. visStageLayer selects the layer;
// visCurLayer tracks the layer currently executing.
var visStageHook func(stage string, out tensor.Array)

var visStageLayer = -1
var visCurLayer = -1

// visionLayerHook, when set, observes each encoder layer output during
// visionForward (test instrumentation).
var visionLayerHook func(layer int, out tensor.Array)

// towerInvFreq is the rotary's j-th inverse frequency.
func towerInvFreq(headDim, j int) float32 {
	dims := headDim / 2
	return float32(1.0 / math.Pow(10000.0, float64(2*j)/float64(dims)))
}

// preciseGelu is _precise_gelu: the erf-form GELU computed in fp32 and cast
// back to the input's dtype.
func preciseGelu(m *Model, x tensor.Array) (tensor.Array, error) {
	f, err := m.b.AsType(x, tensor.Float32, m.s)
	if err != nil {
		return nil, err
	}
	defer f.Free()
	g, err := m.b.GELU(f, true, m.s)
	if err != nil {
		return nil, err
	}
	defer g.Free()
	return m.b.AsType(g, x.Dtype(), m.s)
}

// visionAttention is VisionAttention: per-head q/k/v with the pair rotary
// applied in fp32, one full (unmasked) SDPA, and the output projection.
func (m *Model) visionAttention(v *visionTower, l *visionLayer, hidden tensor.Array, cosA, sinA tensor.Array, tokens int) (tensor.Array, error) {
	b, s := m.b, m.s
	heads, headDim := v.heads, v.headDim

	q, err := l.qProj.Forward(hidden, b, s)
	if err != nil {
		return nil, err
	}
	defer q.Free()
	k, err := l.kProj.Forward(hidden, b, s)
	if err != nil {
		return nil, err
	}
	defer k.Free()
	vv, err := l.vProj.Forward(hidden, b, s)
	if err != nil {
		return nil, err
	}
	defer vv.Free()

	rot := func(x tensor.Array) (tensor.Array, error) {
		// [T, heads*headDim] -> [T, heads, headDim] fp32, rotate adjacent
		// pairs, apply cos/sin, cast back.
		x3, err := b.Reshape(x, []int{tokens, heads, headDim}, s)
		if err != nil {
			return nil, err
		}
		defer x3.Free()
		f, err := b.AsType(x3, tensor.Float32, s)
		if err != nil {
			return nil, err
		}
		defer f.Free()
		halves, err := b.Reshape(f, []int{tokens, heads, headDim / 2, 2}, s)
		if err != nil {
			return nil, err
		}
		defer halves.Free()
		x0, err := b.Slice(halves, []int{0, 0, 0, 0}, []int{tokens, heads, headDim / 2, 1}, []int{1, 1, 1, 1}, s)
		if err != nil {
			return nil, err
		}
		defer x0.Free()
		x1, err := b.Slice(halves, []int{0, 0, 0, 1}, []int{tokens, heads, headDim / 2, 2}, []int{1, 1, 1, 1}, s)
		if err != nil {
			return nil, err
		}
		defer x1.Free()
		neg, err := b.Multiply(x1, m.o.scalar(-1), s)
		if err != nil {
			return nil, err
		}
		defer neg.Free()
		rotated, err := b.ConcatenateAxis([]tensor.Array{neg, x0}, 3, s)
		if err != nil {
			return nil, err
		}
		defer rotated.Free()
		rotFlat, err := b.Reshape(rotated, []int{tokens, heads, headDim}, s)
		if err != nil {
			return nil, err
		}
		defer rotFlat.Free()
		withCos, err := b.Multiply(f, cosA, s)
		if err != nil {
			return nil, err
		}
		defer withCos.Free()
		withSin, err := b.Multiply(rotFlat, sinA, s)
		if err != nil {
			return nil, err
		}
		defer withSin.Free()
		out, err := b.Add(withCos, withSin, s)
		if err != nil {
			return nil, err
		}
		defer out.Free()
		return b.AsType(out, x.Dtype(), s)
	}

	qr, err := rot(q)
	if err != nil {
		return nil, err
	}
	defer qr.Free()
	if visCurLayer == visStageLayer && visStageHook != nil {
		visStageHook("l0_q", qr)
	}
	kr, err := rot(k)
	if err != nil {
		return nil, err
	}
	defer kr.Free()
	if visCurLayer == visStageLayer && visStageHook != nil {
		visStageHook("l0_k", kr)
	}
	vh, err := b.Reshape(vv, []int{tokens, heads, headDim}, s)
	if err != nil {
		return nil, err
	}
	defer vh.Free()
	if visCurLayer == visStageLayer && visStageHook != nil {
		visStageHook("l0_v", vh)
	}

	// [T, heads, D] -> [heads, T, D] -> [1, heads, T, D] for the SDPA.
	headify := func(x tensor.Array) (tensor.Array, error) {
		xt, err := b.TransposeAxes(x, []int{1, 0, 2}, s)
		if err != nil {
			return nil, err
		}
		defer xt.Free()
		return b.Reshape(xt, []int{1, heads, tokens, headDim}, s)
	}
	q4, err := headify(qr)
	if err != nil {
		return nil, err
	}
	defer q4.Free()
	k4, err := headify(kr)
	if err != nil {
		return nil, err
	}
	defer k4.Free()
	v4, err := headify(vh)
	if err != nil {
		return nil, err
	}
	defer v4.Free()

	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	ctx, err := b.FastScaledDotProductAttention(q4, k4, v4, scale, "array", nil, nil, s)
	if err != nil {
		return nil, fmt.Errorf("vision sdpa: %w", err)
	}
	defer ctx.Free()

	if visCurLayer == visStageLayer && visStageHook != nil {
		visStageHook("l0_ctx", ctx)
	}
	// [1, heads, T, D] -> [1, T, heads, D] -> [T, heads*headDim].
	ctxT, err := b.TransposeAxes(ctx, []int{0, 2, 1, 3}, s)
	if err != nil {
		return nil, err
	}
	defer ctxT.Free()
	ctx3, err := b.Reshape(ctxT, []int{tokens, heads * headDim}, s)
	if err != nil {
		return nil, err
	}
	defer ctx3.Free()
	return l.outProj.Forward(ctx3, b, s)
}
