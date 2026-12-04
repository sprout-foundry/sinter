//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/tensor"
)

// forward runs one image through the tower. patches is [numPatches, patchRow]
// in merge-block order; gridTHW is (t, h, w) in patches. It returns
// [numTokens, outHidden] with one row per 2x2 patch group.
func (t *visionTower) forward(patches tensor.Array, gridTHW [3]int, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	cfg := t.cfg
	merge := cfg.SpatialMergeSize
	tf, h, w := gridTHW[0], gridTHW[1], gridTHW[2]
	if tf == 0 {
		tf = 1
	}
	numPatches := h * w
	if shape := patches.Shape(); shape[0] != numPatches*tf {
		return nil, fmt.Errorf("qwen4 vision: %d patch rows for grid %v", shape[0], gridTHW)
	}

	projRaw, err := t.patchW.Forward(patches, b, s)
	if err != nil {
		return nil, fmt.Errorf("vision patch embed: %w", err)
	}
	defer projRaw.Free()
	x, err := addVectorBias(projRaw, t.patchB, numPatches*tf, cfg.HiddenSize, b, s)
	if err != nil {
		return nil, fmt.Errorf("vision patch embed: %w", err)
	}
	pos, err := t.addPosEmbed(x, h, w, tf, b, s)
	x.Free()
	if err != nil {
		return nil, err
	}
	x = pos
	defer x.Free()

	cos, sin, err := t.rotaryTables(h, w, tf, b)
	if err != nil {
		return nil, err
	}
	defer cos.Free()
	defer sin.Free()

	for i := range t.blocks {
		out, err := t.block(&t.blocks[i], x, cos, sin, b, s)
		if err != nil {
			return nil, fmt.Errorf("vision block %d: %w", i, err)
		}
		x.Free()
		x = out
	}
	return t.merge(x, numPatches*tf, merge, b, s)
}

// addPosEmbed resamples the learned side x side position table onto the
// (h, w) grid and adds it to the patch embeddings.
func (t *visionTower) addPosEmbed(x tensor.Array, h, w, tf int, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	cfg := t.cfg
	indices, weights := posInterp(h, w, cfg.SpatialMergeSize, cfg.gridSide())
	n := h * w

	idx, err := b.NewArrayFromInt32(flatten4(indices), []int{n, 4})
	if err != nil {
		return nil, err
	}
	defer idx.Free()
	wt, err := b.NewArrayFromFloat32(flatten4f(weights), []int{n, 4})
	if err != nil {
		return nil, err
	}
	defer wt.Free()
	wtCast, err := b.AsType(wt, x.Dtype(), s)
	if err != nil {
		return nil, err
	}
	defer wtCast.Free()

	// Gather four table rows per patch: [n, 4, 1, hidden].
	rows, err := b.GatherAxis(t.posTable, idx, 0, []int{1, cfg.HiddenSize}, s)
	if err != nil {
		return nil, fmt.Errorf("vision pos_embed gather: %w", err)
	}
	defer rows.Free()
	rowsS, err := b.SqueezeAxis(rows, 2, s)
	if err != nil {
		return nil, err
	}
	defer rowsS.Free()
	wt3, err := b.Reshape(wtCast, []int{n, 4, 1}, s)
	if err != nil {
		return nil, err
	}
	defer wt3.Free()
	weighted, err := b.Multiply(rowsS, wt3, s)
	if err != nil {
		return nil, err
	}
	defer weighted.Free()
	pos, err := b.Sum(weighted, []int{1}, false, s)
	if err != nil {
		return nil, err
	}
	defer pos.Free()

	// The table is resampled once per frame; repeat it for video inputs.
	if tf > 1 {
		rep, err := b.RepeatAxis(pos, tf, 0, s)
		pos.Free()
		if err != nil {
			return nil, err
		}
		pos = rep
	}
	if pos.Dtype() != x.Dtype() {
		posCast, err := b.AsType(pos, x.Dtype(), s)
		pos.Free()
		if err != nil {
			return nil, err
		}
		pos = posCast
	}
	return b.Add(x, pos, s)
}

func flatten4(v [][4]int32) []int32 {
	out := make([]int32, 0, len(v)*4)
	for _, r := range v {
		out = append(out, r[:]...)
	}
	return out
}

func flatten4f(v [][4]float32) []float32 {
	out := make([]float32, 0, len(v)*4)
	for _, r := range v {
		out = append(out, r[:]...)
	}
	return out
}

// rotaryTables builds cos/sin [1, 1, t*h*w, headDim] for the axial RoPE:
// the row angles fill the first quarter of frequencies and the column
// angles the second, then the pair is repeated to cover the head.
func (t *visionTower) rotaryTables(h, w, tf int, b tensor.Backend) (tensor.Array, tensor.Array, error) {
	cfg := t.cfg
	headDim := cfg.headDim()
	spatial := headDim / 2
	nFreq := spatial / 2
	invFreq := make([]float64, nFreq)
	for i := range invFreq {
		invFreq[i] = 1.0 / math.Pow(cfg.RopeTheta, float64(2*i)/float64(spatial))
	}
	hs, ws := axialPositionIDs(tf, h, w, cfg.SpatialMergeSize)
	n := len(hs)
	cosData := make([]float32, n*headDim)
	sinData := make([]float32, n*headDim)
	for i := 0; i < n; i++ {
		base := i * headDim
		for k := 0; k < nFreq; k++ {
			rc := float32(math.Cos(float64(hs[i]) * invFreq[k]))
			rs := float32(math.Sin(float64(hs[i]) * invFreq[k]))
			cc := float32(math.Cos(float64(ws[i]) * invFreq[k]))
			cs := float32(math.Sin(float64(ws[i]) * invFreq[k]))
			cosData[base+k], sinData[base+k] = rc, rs
			cosData[base+nFreq+k], sinData[base+nFreq+k] = cc, cs
		}
		copy(cosData[base+spatial:base+headDim], cosData[base:base+spatial])
		copy(sinData[base+spatial:base+headDim], sinData[base:base+spatial])
	}
	cos, err := b.NewArrayFromFloat32(cosData, []int{1, 1, n, headDim})
	if err != nil {
		return nil, nil, err
	}
	sin, err := b.NewArrayFromFloat32(sinData, []int{1, 1, n, headDim})
	if err != nil {
		cos.Free()
		return nil, nil, err
	}
	return cos, sin, nil
}

// block is the pre-norm attention + MLP block with residuals.
func (t *visionTower) block(blk *visionBlock, x, cos, sin tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	cfg := t.cfg
	seqLen := x.Shape()[0]
	eps := float32(1e-6)

	normed, err := b.LayerNorm(x, blk.norm1W, blk.norm1B, eps, s)
	if err != nil {
		return nil, fmt.Errorf("norm1: %w", err)
	}
	defer normed.Free()
	attn, err := t.attention(blk, normed, seqLen, cos, sin, b, s)
	if err != nil {
		return nil, err
	}
	defer attn.Free()
	h1, err := b.Add(x, attn, s)
	if err != nil {
		return nil, err
	}
	defer h1.Free()

	normed2, err := b.LayerNorm(h1, blk.norm2W, blk.norm2B, eps, s)
	if err != nil {
		return nil, fmt.Errorf("norm2: %w", err)
	}
	defer normed2.Free()
	fc1Raw, err := blk.fc1.Forward(normed2, b, s)
	if err != nil {
		return nil, fmt.Errorf("mlp fc1: %w", err)
	}
	defer fc1Raw.Free()
	fc1, err := addVectorBias(fc1Raw, blk.fc1B, seqLen, cfg.IntermediateSize, b, s)
	if err != nil {
		return nil, err
	}
	defer fc1.Free()
	// The blocks use gelu_pytorch_tanh.
	act, err := b.GELU(fc1, false, s)
	if err != nil {
		return nil, fmt.Errorf("mlp gelu: %w", err)
	}
	defer act.Free()
	fc2Raw, err := blk.fc2.Forward(act, b, s)
	if err != nil {
		return nil, fmt.Errorf("mlp fc2: %w", err)
	}
	defer fc2Raw.Free()
	mlp, err := addVectorBias(fc2Raw, blk.fc2B, seqLen, cfg.HiddenSize, b, s)
	if err != nil {
		return nil, err
	}
	defer mlp.Free()
	return b.Add(h1, mlp, s)
}

func (t *visionTower) attention(blk *visionBlock, x tensor.Array, seqLen int, cos, sin tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	cfg := t.cfg
	heads := cfg.NumHeads
	headDim := cfg.headDim()
	hidden := cfg.HiddenSize

	qkvRaw, err := blk.qkv.Forward(x, b, s)
	if err != nil {
		return nil, fmt.Errorf("qkv: %w", err)
	}
	defer qkvRaw.Free()
	qkv, err := addVectorBias(qkvRaw, blk.qkvB, seqLen, 3*hidden, b, s)
	if err != nil {
		return nil, err
	}
	defer qkv.Free()

	// [seq, 3, heads, headDim] -> q, k, v each [1, heads, seq, headDim].
	qkv4, err := b.Reshape(qkv, []int{seqLen, 3, heads, headDim}, s)
	if err != nil {
		return nil, err
	}
	defer qkv4.Free()
	var qkvParts [3]tensor.Array
	for i := 0; i < 3; i++ {
		sl, serr := b.Slice(qkv4, []int{0, i, 0, 0}, []int{seqLen, i + 1, heads, headDim}, []int{1, 1, 1, 1}, s)
		if serr != nil {
			freeAll(qkvParts[:i])
			return nil, serr
		}
		qkvParts[i] = sl
	}
	defer freeAll(qkvParts[:])

	// [seq, 1, heads, headDim] -> [1, heads, seq, headDim]
	toBHSD := func(a tensor.Array) (tensor.Array, error) {
		four, err := b.Reshape(a, []int{seqLen, heads, headDim}, s)
		if err != nil {
			return nil, err
		}
		defer four.Free()
		return b.TransposeAxes(four, []int{1, 0, 2}, s)
	}
	q, err := toBHSD(qkvParts[0])
	if err != nil {
		return nil, err
	}
	defer q.Free()
	k, err := toBHSD(qkvParts[1])
	if err != nil {
		return nil, err
	}
	defer k.Free()
	v, err := toBHSD(qkvParts[2])
	if err != nil {
		return nil, err
	}
	defer v.Free()

	q4, err := b.Reshape(q, []int{1, heads, seqLen, headDim}, s)
	if err != nil {
		return nil, err
	}
	defer q4.Free()
	k4, err := b.Reshape(k, []int{1, heads, seqLen, headDim}, s)
	if err != nil {
		return nil, err
	}
	defer k4.Free()
	v4, err := b.Reshape(v, []int{1, heads, seqLen, headDim}, s)
	if err != nil {
		return nil, err
	}
	defer v4.Free()

	qR, err := applyVisionRoPE(q4, cos, sin, b, s)
	if err != nil {
		return nil, err
	}
	defer qR.Free()
	kR, err := applyVisionRoPE(k4, cos, sin, b, s)
	if err != nil {
		return nil, err
	}
	defer kR.Free()

	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	ctx, err := b.FastScaledDotProductAttention(qR, kR, v4, scale, "", nil, nil, s)
	if err != nil {
		return nil, fmt.Errorf("vision attention: %w", err)
	}
	defer ctx.Free()
	ctxT, err := b.TransposeAxes(ctx, []int{0, 2, 1, 3}, s)
	if err != nil {
		return nil, err
	}
	defer ctxT.Free()
	ctxFlat, err := b.Reshape(ctxT, []int{seqLen, hidden}, s)
	if err != nil {
		return nil, err
	}
	defer ctxFlat.Free()
	projRaw, err := blk.proj.Forward(ctxFlat, b, s)
	if err != nil {
		return nil, fmt.Errorf("attn proj: %w", err)
	}
	defer projRaw.Free()
	return addVectorBias(projRaw, blk.projB, seqLen, hidden, b, s)
}

// merge folds each merge x merge group of patch rows into one token.
func (t *visionTower) merge(x tensor.Array, numPatches, merge int, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	cfg := t.cfg
	group := merge * merge
	numTokens := numPatches / group
	merged := cfg.HiddenSize * group

	normed, err := b.LayerNorm(x, t.mergerNormW, t.mergerNormB, 1e-6, s)
	if err != nil {
		return nil, fmt.Errorf("merger norm: %w", err)
	}
	defer normed.Free()
	// Patch rows already arrive grouped in merge blocks, so a reshape lines
	// each group up as one row of width hidden*group.
	flat, err := b.Reshape(normed, []int{numTokens, merged}, s)
	if err != nil {
		return nil, fmt.Errorf("merger reshape: %w", err)
	}
	defer flat.Free()
	fc1Raw, err := t.mergerFC1.Forward(flat, b, s)
	if err != nil {
		return nil, fmt.Errorf("merger fc1: %w", err)
	}
	defer fc1Raw.Free()
	fc1, err := addVectorBias(fc1Raw, t.mergerFC1B, numTokens, merged, b, s)
	if err != nil {
		return nil, err
	}
	defer fc1.Free()
	// The merger's nn.GELU() is the exact erf form.
	act, err := b.GELU(fc1, true, s)
	if err != nil {
		return nil, fmt.Errorf("merger gelu: %w", err)
	}
	defer act.Free()
	fc2Raw, err := t.mergerFC2.Forward(act, b, s)
	if err != nil {
		return nil, fmt.Errorf("merger fc2: %w", err)
	}
	defer fc2Raw.Free()
	return addVectorBias(fc2Raw, t.mergerFC2B, numTokens, cfg.OutHiddenSize, b, s)
}

// addVectorBias adds bias (a vector of width) to every row of x.
func addVectorBias(x, bias tensor.Array, rows, width int, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	bRow, err := b.Reshape(bias, []int{1, width}, s)
	if err != nil {
		return nil, err
	}
	defer bRow.Free()
	return b.Add(x, bRow, s)
}

// applyVisionRoPE rotates q or k by the half-split convention:
// out = x*cos + rotateHalf(x)*sin, with cos/sin [1,1,seq,headDim].
func applyVisionRoPE(x, cos, sin tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	shape := x.Shape()
	half := shape[3] / 2
	first, err := b.Slice(x, []int{0, 0, 0, 0}, []int{shape[0], shape[1], shape[2], half}, []int{1, 1, 1, 1}, s)
	if err != nil {
		return nil, err
	}
	defer first.Free()
	second, err := b.Slice(x, []int{0, 0, 0, half}, []int{shape[0], shape[1], shape[2], shape[3]}, []int{1, 1, 1, 1}, s)
	if err != nil {
		return nil, err
	}
	defer second.Free()
	negSecond, err := b.Negative(second, s)
	if err != nil {
		return nil, err
	}
	defer negSecond.Free()
	rotated, err := b.ConcatenateAxis([]tensor.Array{negSecond, first}, 3, s)
	if err != nil {
		return nil, err
	}
	defer rotated.Free()
	a, err := b.Multiply(x, cos, s)
	if err != nil {
		return nil, err
	}
	defer a.Free()
	c, err := b.Multiply(rotated, sin, s)
	if err != nil {
		return nil, err
	}
	defer c.Free()
	return b.Add(a, c, s)
}
