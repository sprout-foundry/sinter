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
