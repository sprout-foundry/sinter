//go:build linux && (arm64 || amd64) && cgo && ggml

package lfm3

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// compiledDecode is the non-MLX placeholder: PrepareCompiledDecode always
// fails, so nothing dereferences a populated one.
type compiledDecode struct{}

var errCompiledUnavailable = fmt.Errorf("lfm3: compiled decode unavailable on non-MLX backend")

func (m *Model) PrepareCompiledDecode(promptLen, maxTokens int, cache *llm.KVCache) error {
	return errCompiledUnavailable
}

func (m *Model) ForwardDecodeCompiled(tokenArr tensor.Array, pos int) (tensor.Array, error) {
	return nil, errCompiledUnavailable
}

func (m *Model) ReleaseCompiledDecode() {}
