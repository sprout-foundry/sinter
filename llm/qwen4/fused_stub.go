//go:build linux && (arm64 || amd64) && cgo && ggml

package qwen4

import (
	"fmt"

	"github.com/sprout-foundry/sinter/tensor"
)

// Non-MLX builds have no fused kernels; callers fall back to eager ops.
var errFusedUnavailable = fmt.Errorf("fused kernels unavailable on non-MLX backend")

func fusedComputeG(aLog, a, dtBias tensor.Array, backend tensor.Backend, stream tensor.Stream) (tensor.Array, error) {
	return nil, errFusedUnavailable
}

func fusedGatedDeltaUpdate(q, k, v, g, beta, state tensor.Array, backend tensor.Backend, stream tensor.Stream) (tensor.Array, tensor.Array, error) {
	return nil, nil, errFusedUnavailable
}
