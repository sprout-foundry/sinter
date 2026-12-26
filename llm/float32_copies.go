//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package llm

import (
	"fmt"

	"github.com/sprout-foundry/sinter/tensor"
)

// KeepFloat32 adds fp32 copies of the projection's floating-point
// parameters, which Forward uses when its input is fp32. MLX would
// otherwise cast each one to fp32 on every such call, one kernel launch per
// parameter; with the copies the result is the same and the casts are gone.
func (l *Linear) KeepFloat32(b tensor.Backend, s tensor.Stream) error {
	if l.f32 != nil {
		return nil
	}
	c := *l
	c.f32 = nil
	for _, p := range []*tensor.Array{&c.wT, &c.w, &c.qScales, &c.qBiases, &c.bias} {
		var err error
		if *p, err = Float32Copy(*p, b, s); err != nil {
			return err
		}
	}
	l.f32 = &c
	return nil
}

// KeepFloat32 is Linear.KeepFloat32 for the output projection, used by
// Logits.
func (e *Embedding) KeepFloat32(b tensor.Backend, s tensor.Stream) error {
	if e.f32 != nil {
		return nil
	}
	c := *e
	c.f32 = nil
	for _, p := range []*tensor.Array{&c.wT, &c.qScales, &c.qBiases} {
		var err error
		if *p, err = Float32Copy(*p, b, s); err != nil {
			return err
		}
	}
	e.f32 = &c
	return nil
}

// Float32Copy returns an evaluated fp32 copy of a, or a itself when a is
// nil, already fp32, or not floating point.
func Float32Copy(a tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	if a == nil || a.Dtype() == tensor.Float32 || (a.Dtype() != tensor.BFloat16 && a.Dtype() != tensor.Float16) {
		return a, nil
	}
	c, err := b.AsType(a, tensor.Float32, s)
	if err != nil {
		return nil, fmt.Errorf("fp32 copy of %v: %w", a.Shape(), err)
	}
	if err := c.Eval(); err != nil {
		c.Free()
		return nil, fmt.Errorf("fp32 copy of %v: %w", a.Shape(), err)
	}
	return c, nil
}

// RowRange returns output rows [lo, hi) of a quantized projection as views
// of its parameters, so a call that needs only some of a merged
// projection's outputs reads only their weights.
func (l *Linear) RowRange(b tensor.Backend, s tensor.Stream, lo, hi int) (*Linear, error) {
	if l.qW == nil || l.w != nil || l.wT != nil {
		return nil, fmt.Errorf("row range: needs a quantized projection")
	}
	rows := func(a tensor.Array) (tensor.Array, error) {
		if a == nil {
			return nil, nil
		}
		shape := a.Shape()
		start := make([]int, len(shape))
		stop := append([]int(nil), shape...)
		strides := make([]int, len(shape))
		for i := range strides {
			strides[i] = 1
		}
		start[0], stop[0] = lo, hi
		v, err := b.Slice(a, start, stop, strides, s)
		if err != nil {
			return nil, err
		}
		if err := v.Eval(); err != nil {
			v.Free()
			return nil, err
		}
		return v, nil
	}
	slice := func(src *Linear) (*Linear, error) {
		out := &Linear{qGroupSize: src.qGroupSize, qBits: src.qBits, qMode: src.qMode}
		for _, p := range []struct {
			dst *tensor.Array
			src tensor.Array
		}{
			{&out.qW, src.qW}, {&out.qScales, src.qScales}, {&out.qBiases, src.qBiases}, {&out.bias, src.bias},
		} {
			var err error
			if *p.dst, err = rows(p.src); err != nil {
				out.Free()
				return nil, fmt.Errorf("row range: %w", err)
			}
		}
		return out, nil
	}
	out, err := slice(l)
	if err != nil {
		return nil, err
	}
	if l.f32 != nil {
		f, err := slice(l.f32)
		if err != nil {
			out.Free()
			return nil, err
		}
		freeArr(f.qW)
		f.qW = out.qW
		out.f32 = f
	}
	return out, nil
}
