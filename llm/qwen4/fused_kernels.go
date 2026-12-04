//go:build darwin && arm64 && cgo

package qwen4

import (
	"fmt"
	"sync"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// computeGKernelSource: g = exp(-exp(A_log) * softplus(a + dt_bias)), fp32.
// a_log and dt_bias are [Hv]; a is [B,S,Hv]. One thread per output element.
const computeGKernelSource = `
    auto idx = thread_position_in_grid.z;
    auto a_val = static_cast<float>(a[idx]);
    auto bias_idx = idx % Hv;
    auto bias_val = static_cast<float>(dt_bias[bias_idx]);
    auto sp = log1p(exp(a_val + bias_val));
    auto alog_val = static_cast<float>(a_log[bias_idx]);
    auto ex = exp(alog_val);
    out[idx] = static_cast<float>(exp(-ex * sp));
`

var (
	fusedKernelsMu sync.Mutex
	computeGKernel *mlx.MetalKernel
)

func getComputeGKernel() (*mlx.MetalKernel, error) {
	fusedKernelsMu.Lock()
	defer fusedKernelsMu.Unlock()
	if computeGKernel != nil {
		return computeGKernel, nil
	}
	k, err := mlx.NewMetalKernel(
		"compute_g",
		[]string{"a_log", "a", "dt_bias"},
		[]string{"out"},
		computeGKernelSource,
		true,
		false,
	)
	if err != nil {
		return nil, err
	}
	computeGKernel = k
	return k, nil
}

// mlxGuard rejects backends the Metal kernels cannot run on.
func mlxGuard(backend tensor.Backend) error {
	if !backend.Available() || backend.Name() != "metal" {
		return fmt.Errorf("fused kernel requires the MLX Metal backend")
	}
	return nil
}

// fusedComputeG is decayGate as one Metal kernel launch.
func fusedComputeG(aLog, a, dtBias tensor.Array, backend tensor.Backend, stream tensor.Stream) (tensor.Array, error) {
	if err := mlxGuard(backend); err != nil {
		return nil, err
	}
	mlxA := a.(*mlx.Array)
	mlxAlog := aLog.(*mlx.Array)
	mlxDtBias := dtBias.(*mlx.Array)
	mlxStream := stream.(*mlx.Stream)

	kernel, err := getComputeGKernel()
	if err != nil {
		return nil, err
	}

	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg(mlxA.Shape(), mlx.Float32); err != nil {
		return nil, err
	}
	if err := cfg.SetGrid(1, 1, mlxA.Size()); err != nil {
		return nil, err
	}
	if err := cfg.SetThreadGroup(1, 1, 256); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgInt("Hv", mlxDtBias.Size()); err != nil {
		return nil, err
	}

	outs, err := kernel.Apply([]*mlx.Array{mlxAlog, mlxA, mlxDtBias}, cfg, mlxStream)
	if err != nil {
		return nil, fmt.Errorf("fused compute_g: %w", err)
	}
	if len(outs) != 1 {
		for _, o := range outs {
			o.Free()
		}
		return nil, fmt.Errorf("fused compute_g: expected 1 output got %d", len(outs))
	}
	return outs[0], nil
}
