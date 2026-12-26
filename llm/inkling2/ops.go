//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"fmt"

	"github.com/sprout-foundry/sinter/tensor"
)

// ops bundles the backend and stream so the forward pass reads as model
// math rather than error plumbing.
type ops struct {
	b tensor.Backend
	s tensor.Stream

	// m is the model the ops run for; the fused kernels need its config
	// and stream type.
	m *Model
	// scalars caches the constant scalars the forward pass multiplies by.
	// They are created once per model instead of per layer visit: the pass
	// runs 48 visits per token, so allocating them inline would churn
	// hundreds of one-element arrays per decode step.
	scalars map[float32]tensor.Array
	ones    map[tensor.Dtype]tensor.Array

	// onesRows caches the all-ones rows the clip kernel uses as a neutral
	// scale, by row width. zeroVecs holds the neutral residuals for the conv
	// kernels, by width.
	onesRows map[int]tensor.Array
	zeroVecs map[int]tensor.Array
}

// scalar returns a cached one-element array holding v.
// one returns the scalar 1 in dtype dt, so a multiply by it copies an array
// into a packed, contiguous result without changing its dtype.
func (o *ops) one(dt tensor.Dtype) tensor.Array {
	if o.ones == nil {
		o.ones = map[tensor.Dtype]tensor.Array{}
	}
	if a, ok := o.ones[dt]; ok {
		return a
	}
	a := o.scalar(1)
	if dt != tensor.Float32 {
		c, err := o.b.AsType(a, dt, o.s)
		if err != nil {
			panic(fmt.Sprintf("inkling2: one %v: %v", dt, err))
		}
		a = c
	}
	o.ones[dt] = a
	return a
}

// packed returns x as a packed, contiguous copy: the fused kernels index
// their inputs as consecutive rows, which a column slice of a wider array
// is not once it has more than one row.
func (o *ops) packed(x tensor.Array) (tensor.Array, error) {
	return o.b.Multiply(x, o.one(x.Dtype()), o.s)
}

func (o *ops) scalar(v float32) tensor.Array {
	if a, ok := o.scalars[v]; ok {
		return a
	}
	a, err := o.b.NewArrayFromFloat32([]float32{v}, []int{1})
	if err != nil {
		panic(fmt.Sprintf("inkling2: scalar %g: %v", v, err))
	}
	if o.scalars == nil {
		o.scalars = make(map[float32]tensor.Array)
	}
	o.scalars[v] = a
	return a
}

// freeScalars releases the cached constants.
func (o *ops) freeScalars() {
	for _, a := range o.scalars {
		a.Free()
	}
	o.scalars = nil
	for d, a := range o.onesRows {
		a.Free()
		delete(o.onesRows, d)
	}
	for d, a := range o.zeroVecs {
		a.Free()
		delete(o.zeroVecs, d)
	}
}

func (o *ops) rmsNorm(x, weight tensor.Array, eps float32) (tensor.Array, error) {
	if o.m.w != nil {
		weight = o.m.w.float32For(weight, x)
	}
	out, err := o.b.FastRMSNorm(x, weight, eps, o.s)
	if err != nil {
		return nil, fmt.Errorf("rms norm: %w", err)
	}
	return out, nil
}

// unweightedRMSNorm normalizes over the last axis with no learned scale. Used
// for the message gates, value states and the block-residual attention keys.
//
// The result is float32 whatever x is: the block snapshots and the value
// cache are carried at that precision.
func (o *ops) unweightedRMSNorm(x tensor.Array, eps float32, outShape []int) (tensor.Array, error) {
	if out, err := o.m.fusedRMSRows(x, eps, tensor.Float32, outShape); err == nil {
		return out, nil
	}
	if x.Dtype() != tensor.Float32 {
		f, err := o.b.AsType(x, tensor.Float32, o.s)
		if err != nil {
			return nil, fmt.Errorf("unweighted rms cast: %w", err)
		}
		defer f.Free()
		x = f
	}
	out, err := o.b.FastRMSNorm(x, nil, eps, o.s)
	if err != nil {
		return nil, fmt.Errorf("unweighted rms norm: %w", err)
	}
	if isHeadsMajor(outShape) {
		return o.headsMajorFallback(out, nil, outShape)
	}
	return out, nil
}

// l2Clip scales each last-axis vector down to threshold when its L2 norm is
// larger; shorter vectors are unchanged. With a scale, the vector is first
// multiplied by it per element (the learned per-head scale on q and rel).
// The result is in x's dtype, as the reference's cast-back does.
func (o *ops) l2Clip(x tensor.Array, threshold float32, outShape []int) (tensor.Array, error) {
	return o.l2ClipScaled(x, nil, threshold, outShape)
}

// l2ClipScaled is l2Clip with a per-element scale applied first: the
// learned per-head scale on q and rel.
func (o *ops) l2ClipScaled(x, scale tensor.Array, threshold float32, outShape []int) (tensor.Array, error) {
	if out, err := o.m.fusedL2Clip(x, scale, threshold, 1, outShape); err == nil {
		return out, nil
	}
	out, err := o.l2ClipOps(x, scale, threshold)
	return o.headsMajorFallback(out, err, outShape)
}

// headsMajorFallback finishes an op-form result for a heads-major outShape
// ([1, heads, rows, D]): the op form works in x's [rows, heads, D] layout,
// so the result is transposed. Other outShapes pass through.
func (o *ops) headsMajorFallback(out tensor.Array, err error, outShape []int) (tensor.Array, error) {
	if err != nil {
		return nil, err
	}
	if !isHeadsMajor(outShape) {
		return out, nil
	}
	tr, terr := o.b.TransposeAxes(out, []int{0, 2, 1, 3}, o.s)
	out.Free()
	if terr != nil {
		return nil, terr
	}
	return tr, nil
}

// isHeadsMajor reports whether outShape is a [1, heads, rows, D] layout.
func isHeadsMajor(outShape []int) bool {
	return len(outShape) == 4 && outShape[0] == 1 && outShape[2] > 1
}

// l2ClipScaledTau is l2ClipScaled followed by a factor applied after the
// clip (the full layers' log scale), in one kernel.
func (o *ops) l2ClipScaledTau(x, scale, tau tensor.Array, threshold float32, outShape []int) (tensor.Array, error) {
	// The kernel reads tau per query row, so a [rows] tau is fine too.
	if tau != nil && tau.Dtype() == tensor.Float32 {
		out, err := o.m.fusedL2ClipTau(x, scale, tau, threshold, outShape)
		if err == nil {
			return out, nil
		}
	}
	out, err := o.l2ClipScaled(x, scale, threshold, outShape)
	if err != nil {
		return nil, err
	}
	if tau == nil {
		return out, nil
	}
	defer out.Free()
	rank := len(out.Shape())
	factorShape := make([]int, rank)
	for i := range factorShape {
		factorShape[i] = 1
	}
	// x is [1, heads, rows, D] (q) or [1, rows, heads, D] (rel): the tau
	// axis is the one whose length matches it.
	switch {
	case rank == 4 && out.Shape()[2] == tau.Size():
		factorShape[2] = tau.Size()
	case rank == 4 && out.Shape()[1] == tau.Size():
		factorShape[1] = tau.Size()
	}
	f4, err := o.b.Reshape(tau, factorShape, o.s)
	if err != nil {
		return nil, fmt.Errorf("log scale reshape: %w", err)
	}
	defer f4.Free()
	return o.b.Multiply(out, f4, o.s)
}

func (o *ops) l2ClipOps(x, scale tensor.Array, threshold float32) (tensor.Array, error) {
	// The multi-op form works in fp32 and casts back, like the kernel.
	inDtype := x.Dtype()
	if scale != nil {
		xh, err := o.b.Reshape(x, []int{x.Shape()[0], x.Shape()[1], x.Shape()[2], x.Shape()[3]}, o.s)
		if err != nil {
			return nil, fmt.Errorf("l2 clip scale reshape: %w", err)
		}
		defer xh.Free()
		if scale.Dtype() != tensor.Float32 {
			f, cerr := o.b.AsType(scale, tensor.Float32, o.s)
			if cerr != nil {
				return nil, fmt.Errorf("l2 clip scale cast: %w", cerr)
			}
			defer f.Free()
			scale = f
		}
		s4, err := o.b.Reshape(scale, []int{1, 1, scale.Shape()[0], scale.Shape()[1]}, o.s)
		if err != nil {
			return nil, fmt.Errorf("l2 clip scale shape: %w", err)
		}
		defer s4.Free()
		scaled, err := o.b.Multiply(xh, s4, o.s)
		if err != nil {
			return nil, fmt.Errorf("l2 clip scale: %w", err)
		}
		x = scaled
		defer scaled.Free()
	}
	if x.Dtype() != tensor.Float32 {
		f, err := o.b.AsType(x, tensor.Float32, o.s)
		if err != nil {
			return nil, fmt.Errorf("l2 clip cast: %w", err)
		}
		defer f.Free()
		x = f
	}
	sq, err := o.b.Square(x, o.s)
	if err != nil {
		return nil, fmt.Errorf("l2 clip square: %w", err)
	}
	defer sq.Free()

	sum, err := o.b.Sum(sq, []int{-1}, true, o.s)
	if err != nil {
		return nil, fmt.Errorf("l2 clip sum: %w", err)
	}
	defer sum.Free()

	norm, err := o.b.Sqrt(sum, o.s)
	if err != nil {
		return nil, fmt.Errorf("l2 clip sqrt: %w", err)
	}
	defer norm.Free()

	denom, err := o.b.Add(norm, o.scalar(1e-6), o.s)
	if err != nil {
		return nil, fmt.Errorf("l2 clip eps: %w", err)
	}
	defer denom.Free()

	ratio, err := o.b.Divide(o.scalar(threshold), denom, o.s)
	if err != nil {
		return nil, fmt.Errorf("l2 clip ratio: %w", err)
	}
	defer ratio.Free()

	// clamp(max=1): 1 - relu(1 - ratio), since the backend has no min op.
	one := o.scalar(1)
	inv, err := o.b.Subtract(one, ratio, o.s)
	if err != nil {
		return nil, fmt.Errorf("l2 clip invert: %w", err)
	}
	defer inv.Free()

	relu, err := o.b.Maximum(inv, o.scalar(0), o.s)
	if err != nil {
		return nil, fmt.Errorf("l2 clip relu: %w", err)
	}
	defer relu.Free()

	clamp, err := o.b.Subtract(one, relu, o.s)
	if err != nil {
		return nil, fmt.Errorf("l2 clip clamp: %w", err)
	}
	defer clamp.Free()

	out, err := o.b.Multiply(x, clamp, o.s)
	if err != nil {
		return nil, fmt.Errorf("l2 clip apply: %w", err)
	}
	if inDtype != tensor.Float32 {
		cast, cerr := o.b.AsType(out, inDtype, o.s)
		out.Free()
		if cerr != nil {
			return nil, fmt.Errorf("l2 clip cast back: %w", cerr)
		}
		out = cast
	}
	return out, nil
}

// logScale multiplies by 1 + alpha*log(max((pos+1)/floor, 1)). pos is the
// query position; the factor is per position and broadcast over heads and
// head dims.
func (o *ops) logScale(x, pos tensor.Array, alpha float64, floor int) (tensor.Array, error) {
	shifted, err := o.b.Add(pos, o.scalar(1), o.s)
	if err != nil {
		return nil, fmt.Errorf("log scale shift: %w", err)
	}
	defer shifted.Free()

	ratio, err := o.b.Divide(shifted, o.scalar(float32(floor)), o.s)
	if err != nil {
		return nil, fmt.Errorf("log scale ratio: %w", err)
	}
	defer ratio.Free()

	clamped, err := o.b.Maximum(ratio, o.scalar(1), o.s)
	if err != nil {
		return nil, fmt.Errorf("log scale clamp: %w", err)
	}
	defer clamped.Free()

	lg, err := o.b.Log(clamped, o.s)
	if err != nil {
		return nil, fmt.Errorf("log scale log: %w", err)
	}
	defer lg.Free()

	scaled, err := o.b.Multiply(lg, o.scalar(float32(alpha)), o.s)
	if err != nil {
		return nil, fmt.Errorf("log scale alpha: %w", err)
	}
	defer scaled.Free()

	factor, err := o.b.Add(scaled, o.scalar(1), o.s)
	if err != nil {
		return nil, fmt.Errorf("log scale factor: %w", err)
	}
	defer factor.Free()

	// x is [B, L, ...] and pos is [B, L]: reshape the factor to
	// [B, L, 1, 1, ...] so it broadcasts over every trailing axis.
	rank := len(x.Shape())
	factorShape := make([]int, rank)
	factorShape[0] = 1
	factorShape[1] = pos.Shape()[1]
	for i := 2; i < rank; i++ {
		factorShape[i] = 1
	}
	f4, err := o.b.Reshape(factor, factorShape, o.s)
	if err != nil {
		return nil, fmt.Errorf("log scale reshape: %w", err)
	}
	defer f4.Free()

	out, err := o.b.Multiply(x, f4, o.s)
	if err != nil {
		return nil, fmt.Errorf("log scale apply: %w", err)
	}
	return out, nil
}

// softcap applies tanh(x/softcap)*softcap.
func (o *ops) softcap(x tensor.Array, cap float32) (tensor.Array, error) {
	scaled, err := o.b.Divide(x, o.scalar(cap), o.s)
	if err != nil {
		return nil, fmt.Errorf("softcap divide: %w", err)
	}
	defer scaled.Free()

	th, err := o.b.Tanh(scaled, o.s)
	if err != nil {
		return nil, fmt.Errorf("softcap tanh: %w", err)
	}
	defer th.Free()

	out, err := o.b.Multiply(th, o.scalar(cap), o.s)
	if err != nil {
		return nil, fmt.Errorf("softcap multiply: %w", err)
	}
	return out, nil
}

// silu computes x*sigmoid(x).
func (o *ops) silu(x tensor.Array) (tensor.Array, error) {
	sig, err := o.b.Sigmoid(x, o.s)
	if err != nil {
		return nil, fmt.Errorf("silu sigmoid: %w", err)
	}
	defer sig.Free()

	out, err := o.b.Multiply(x, sig, o.s)
	if err != nil {
		return nil, fmt.Errorf("silu multiply: %w", err)
	}
	return out, nil
}
