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

	// scalars caches the constant scalars the forward pass multiplies by.
	// They are created once per model instead of per layer visit: the pass
	// runs 48 visits per token, so allocating them inline would churn
	// hundreds of one-element arrays per decode step.
	scalars map[float32]tensor.Array
}

// scalar returns a cached one-element array holding v.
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
}

func (o *ops) rmsNorm(x, weight tensor.Array, eps float32) (tensor.Array, error) {
	out, err := o.b.FastRMSNorm(x, weight, eps, o.s)
	if err != nil {
		return nil, fmt.Errorf("rms norm: %w", err)
	}
	return out, nil
}

// unweightedRMSNorm normalizes over the last axis with no learned scale. Used
// for the message gates, value states and the block-residual attention keys.
func (o *ops) unweightedRMSNorm(x tensor.Array, eps float32) (tensor.Array, error) {
	sq, err := o.b.Square(x, o.s)
	if err != nil {
		return nil, fmt.Errorf("unweighted rms square: %w", err)
	}
	defer sq.Free()

	mean, err := o.b.Mean(sq, []int{-1}, true, o.s)
	if err != nil {
		return nil, fmt.Errorf("unweighted rms mean: %w", err)
	}
	defer mean.Free()

	denom, err := o.b.Add(mean, o.scalar(eps), o.s)
	if err != nil {
		return nil, fmt.Errorf("unweighted rms eps: %w", err)
	}
	defer denom.Free()

	rsqrt, err := o.b.Power(denom, -0.5, o.s)
	if err != nil {
		return nil, fmt.Errorf("unweighted rms rsqrt: %w", err)
	}
	defer rsqrt.Free()

	out, err := o.b.Multiply(x, rsqrt, o.s)
	if err != nil {
		return nil, fmt.Errorf("unweighted rms scale: %w", err)
	}
	return out, nil
}

// l2Clip scales each last-axis vector down to threshold when its L2 norm is
// larger; shorter vectors are unchanged.
func (o *ops) l2Clip(x tensor.Array, threshold float32) (tensor.Array, error) {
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

	eps := o.scalar(1e-6)
	denom, err := o.b.Add(norm, eps, o.s)
	if err != nil {
		return nil, fmt.Errorf("l2 clip eps: %w", err)
	}
	defer denom.Free()

	ratio, err := o.b.Divide(o.scalar(threshold), denom, o.s)
	if err != nil {
		return nil, fmt.Errorf("l2 clip ratio: %w", err)
	}

	// clamp(max=1): a vector shorter than the threshold is left alone.
	// Expressed as 1 - relu(1 - ratio) since the backend has no min op.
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

	scale, err := o.b.Subtract(one, relu, o.s)
	if err != nil {
		return nil, fmt.Errorf("l2 clip clamp: %w", err)
	}
	defer scale.Free()

	out, err := o.b.Multiply(x, scale, o.s)
	if err != nil {
		return nil, fmt.Errorf("l2 clip apply: %w", err)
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

	ratio, err := o.b.Divide(shifted, o.scalar(float32(floor)), o.s)
	if err != nil {
		return nil, fmt.Errorf("log scale ratio: %w", err)
	}

	clamped, err := o.b.Maximum(ratio, o.scalar(1), o.s)
	if err != nil {
		return nil, fmt.Errorf("log scale clamp: %w", err)
	}
	defer clamped.Free()

	lg, err := o.b.Log(clamped, o.s)
	if err != nil {
		return nil, fmt.Errorf("log scale log: %w", err)
	}

	scaled, err := o.b.Multiply(lg, o.scalar(float32(alpha)), o.s)
	if err != nil {
		return nil, fmt.Errorf("log scale alpha: %w", err)
	}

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

	th, err := o.b.Tanh(scaled, o.s)
	if err != nil {
		return nil, fmt.Errorf("softcap tanh: %w", err)
	}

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
