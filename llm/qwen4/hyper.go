//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// gatedResidual is one hyper-connection block. The residual stream is hc
// parallel streams of width d (stored as one [..., hc*d] tensor); a block
// reads a weighted mean of the normalized streams for its sublayer input and
// returns per-stream gates that inject the sublayer's output back.
//
//	normed = hc_norm(hyper)                       [..., hc, d]
//	down   = mix_down(normed)                     [..., lowrank (+ hc)]
//	w      = sigmoid(mix_up(silu(down[:, :lowrank] / hc)))
//	mixed  = mean_streams(w * normed)             [..., d]
//	inject = 2 * sigmoid(down[:, lowrank:] / hc)  [..., hc]   (combine only)
type gatedResidual struct {
	hcNorm  tensor.Array // [hc*d]
	mixDown *llm.Linear  // [hc*d, lowrank (+ hc)]
	mixUp   *llm.Linear  // [lowrank, hc*d]
	hc      int
	d       int
	lowrank int
	combine bool
}

func newGatedResidual(cfg *Config, combine bool) *gatedResidual {
	return &gatedResidual{
		hc:      cfg.HCCount,
		d:       cfg.HiddenSize,
		lowrank: cfg.HCLowrank,
		combine: combine,
	}
}

func (g *gatedResidual) loadWeights(ld *loader, name string) error {
	var err error
	if g.hcNorm, err = ld.norm(name + ".hc_norm"); err != nil {
		return fmt.Errorf("hc_norm: %w", err)
	}
	if g.mixDown, err = ld.linear(name + ".input_mix_weight_down"); err != nil {
		return fmt.Errorf("input_mix_weight_down: %w", err)
	}
	if g.mixUp, err = ld.linear(name + ".input_mix_weight_up"); err != nil {
		return fmt.Errorf("input_mix_weight_up: %w", err)
	}
	return nil
}

func (g *gatedResidual) free() {
	freeArr(g.hcNorm)
	for _, l := range []*llm.Linear{g.mixDown, g.mixUp} {
		if l != nil {
			l.Free()
		}
	}
}

// groupedRMSNorm is the hyper-connection norm: an RMSNorm over each stream of
// width group (no weight), then a per-element scale by weight.
func groupedRMSNorm(x, weight tensor.Array, group int, eps float32, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	shape := x.Shape()
	last := len(shape) - 1
	grouped := append(append([]int{}, shape[:last]...), shape[last]/group, group)
	xg, err := b.Reshape(x, grouped, s)
	if err != nil {
		return nil, err
	}
	defer xg.Free()
	normed, err := b.FastRMSNorm(xg, nil, eps, s)
	if err != nil {
		return nil, fmt.Errorf("hc rms_norm: %w", err)
	}
	defer normed.Free()
	flat, err := b.Reshape(normed, shape, s)
	if err != nil {
		return nil, err
	}
	defer flat.Free()
	return b.Multiply(flat, weight, s)
}

// forward returns the sublayer input, and the inject gates when combine is set.
func (g *gatedResidual) forward(hyper tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, tensor.Array, error) {
	shape := hyper.Shape()
	last := len(shape) - 1

	normed, err := groupedRMSNorm(hyper, g.hcNorm, g.d, 1e-6, b, s)
	if err != nil {
		return nil, nil, err
	}
	defer normed.Free()

	down, err := g.mixDown.Forward(normed, b, s)
	if err != nil {
		return nil, nil, fmt.Errorf("mix_down: %w", err)
	}
	defer down.Free()

	// w = sigmoid(mix_up(silu(down[:, :lowrank] / hc)))
	low, err := sliceLast(b, s, down, 0, g.lowrank)
	if err != nil {
		return nil, nil, err
	}
	defer low.Free()
	scaled, err := divScalar(b, s, low, float32(g.hc))
	if err != nil {
		return nil, nil, err
	}
	defer scaled.Free()
	activated, err := llm.SiLU(scaled, b, s)
	if err != nil {
		return nil, nil, err
	}
	defer activated.Free()
	up, err := g.mixUp.Forward(activated, b, s)
	if err != nil {
		return nil, nil, fmt.Errorf("mix_up: %w", err)
	}
	defer up.Free()
	w, err := b.Sigmoid(up, s)
	if err != nil {
		return nil, nil, err
	}
	defer w.Free()

	// mixed = mean over streams of w * normed.
	streamShape := append(append([]int{}, shape[:last]...), g.hc, g.d)
	wS, err := b.Reshape(w, streamShape, s)
	if err != nil {
		return nil, nil, err
	}
	defer wS.Free()
	nS, err := b.Reshape(normed, streamShape, s)
	if err != nil {
		return nil, nil, err
	}
	defer nS.Free()
	prod, err := b.Multiply(wS, nS, s)
	if err != nil {
		return nil, nil, err
	}
	defer prod.Free()
	// prod is [..., hc, d]; the stream axis sits at the old last axis.
	mixed, err := b.Mean(prod, []int{last}, false, s)
	if err != nil {
		return nil, nil, err
	}
	if !g.combine {
		return mixed, nil, nil
	}

	// inject = 2 * sigmoid(down[:, lowrank:] / hc)
	tail, err := sliceLast(b, s, down, g.lowrank, g.lowrank+g.hc)
	if err != nil {
		mixed.Free()
		return nil, nil, err
	}
	defer tail.Free()
	tailScaled, err := divScalar(b, s, tail, float32(g.hc))
	if err != nil {
		mixed.Free()
		return nil, nil, err
	}
	defer tailScaled.Free()
	injectSig, err := b.Sigmoid(tailScaled, s)
	if err != nil {
		mixed.Free()
		return nil, nil, err
	}
	defer injectSig.Free()
	inject, err := mulScalar(b, s, injectSig, 2)
	if err != nil {
		mixed.Free()
		return nil, nil, err
	}
	return mixed, inject, nil
}

// inject adds x to every stream, scaled per stream:
// hyper + concat_s(x * inject_s).
func inject(b tensor.Backend, s tensor.Stream, hyper, x, injectGates tensor.Array, hc int) (tensor.Array, error) {
	xShape := x.Shape()
	last := len(xShape) - 1
	// x [..., d] -> [..., 1, d]; gates [..., hc] -> [..., hc, 1].
	xS, err := b.Reshape(x, append(append([]int{}, xShape[:last]...), 1, xShape[last]), s)
	if err != nil {
		return nil, err
	}
	defer xS.Free()
	gS, err := b.Reshape(injectGates, append(append([]int{}, xShape[:last]...), hc, 1), s)
	if err != nil {
		return nil, err
	}
	defer gS.Free()
	scaled, err := b.Multiply(xS, gS, s)
	if err != nil {
		return nil, err
	}
	defer scaled.Free()
	flat, err := b.Reshape(scaled, append(append([]int{}, xShape[:last]...), hc*xShape[last]), s)
	if err != nil {
		return nil, err
	}
	defer flat.Free()
	return b.Add(hyper, flat, s)
}

func divScalar(b tensor.Backend, s tensor.Stream, x tensor.Array, v float32) (tensor.Array, error) {
	c, err := b.NewArrayFromFloat32([]float32{v}, []int{1})
	if err != nil {
		return nil, err
	}
	defer c.Free()
	cast, err := b.AsType(c, x.Dtype(), s)
	if err != nil {
		return nil, err
	}
	defer cast.Free()
	return b.Divide(x, cast, s)
}

func mulScalar(b tensor.Backend, s tensor.Stream, x tensor.Array, v float32) (tensor.Array, error) {
	c, err := b.NewArrayFromFloat32([]float32{v}, []int{1})
	if err != nil {
		return nil, err
	}
	defer c.Free()
	cast, err := b.AsType(c, x.Dtype(), s)
	if err != nil {
		return nil, err
	}
	defer cast.Free()
	return b.Multiply(x, cast, s)
}
