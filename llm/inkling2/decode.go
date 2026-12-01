//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// ForwardDecodeArgmax runs one decode step and returns the argmax token,
// computed on the GPU. Greedy generation otherwise transfers the whole
// [vocab] logits vector to the CPU on every step.
func (m *Model) ForwardDecodeArgmax(tokenID int, pos int, cache *llm.KVCache) (int, error) {
	logits, err := m.decodeLogits(tokenID, pos, cache)
	if err != nil {
		return 0, err
	}
	defer logits.Free()
	return m.argmaxOf(logits)
}

// ForwardDecodeArgmaxArray implements llm.PipelinedGreedyArchitecture: it
// chains the next step's graph onto an unevaluated token array instead of
// reading the token back to a Go int first.
func (m *Model) ForwardDecodeArgmaxArray(tokenArr tensor.Array, pos int, cache *llm.KVCache) (tensor.Array, error) {
	logits, err := m.decodeLogitsArray(tokenArr, pos, cache)
	if err != nil {
		return nil, err
	}
	defer logits.Free()

	idx, err := m.b.ArgMax(logits, false, m.s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: argmax: %w", err)
	}
	idx64, err := m.b.AsType(idx, tensor.Int64, m.s)
	idx.Free()
	if err != nil {
		return nil, fmt.Errorf("inkling2: argmax cast: %w", err)
	}
	next, err := m.b.Reshape(idx64, []int{1, 1}, m.s)
	idx64.Free()
	if err != nil {
		return nil, fmt.Errorf("inkling2: argmax reshape: %w", err)
	}
	if err := next.AsyncEval(); err != nil {
		next.Free()
		return nil, fmt.Errorf("inkling2: async eval: %w", err)
	}
	return next, nil
}

// decodeLogits runs one token through the decoder and returns its logits
// array, still on the GPU.
func (m *Model) decodeLogits(tokenID int, pos int, cache *llm.KVCache) (tensor.Array, error) {
	ids, err := m.b.NewArrayFromInt64([]int64{int64(tokenID)}, []int{1, 1})
	if err != nil {
		return nil, fmt.Errorf("inkling2: decode ids: %w", err)
	}
	defer ids.Free()
	return m.decodeLogitsArray(ids, pos, cache)
}

// decodeLogitsArray is decodeLogits' shared body. ids may still be an
// unevaluated lazy node; the embedding gather chains onto it.
func (m *Model) decodeLogitsArray(ids tensor.Array, pos int, cache *llm.KVCache) (tensor.Array, error) {
	h, err := m.w.embedTokens.Lookup(ids, m.b, m.s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: embed: %w", err)
	}
	defer h.Free()

	h, err = m.b.Reshape(h, []int{1, 1, m.cfg.HiddenSize}, m.s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: embed reshape: %w", err)
	}
	defer h.Free()

	h, err = m.o.rmsNorm(h, m.w.embedNorm, float32(m.cfg.RMSNormEPS))
	if err != nil {
		return nil, fmt.Errorf("inkling2: embed norm: %w", err)
	}
	defer h.Free()

	posArr, err := m.positions(pos, 1)
	if err != nil {
		return nil, err
	}
	defer posArr.Free()

	empty, err := m.b.Zeros([]int{0, 1, 1, m.cfg.HiddenSize}, tensor.Float32, m.s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: block init: %w", err)
	}
	defer empty.Free()

	// The loop, message gates and block snapshots are identical to the
	// prefill path; only the sequence length differs.
	out, blocks, err := m.runDecoder(h, empty, posArr, 1, pos, cache)
	if err != nil {
		return nil, err
	}
	defer out.Free()
	defer blocks.Free()

	if cache != nil {
		if err := m.trimLocalSlots(cache, false); err != nil {
			return nil, err
		}
		if err := cache.FlushPending(); err != nil {
			return nil, fmt.Errorf("inkling2: flush kv cache: %w", err)
		}
	}
	return m.logitsFromHidden(out, blocks, 1, cache)
}

// argmaxOf returns the vocabulary argmax of a [1, 1, vocab] logits array.
// The checkpoint pads the vocabulary; the pad rows are not real tokens and
// must not take part in the argmax, so the array is sliced to the unpadded
// size first (ForwardDecode truncates its float output the same way).
func (m *Model) argmaxOf(logits tensor.Array) (int, error) {
	if n := m.cfg.UnpaddedVocabSize; n > 0 {
		shape := logits.Shape()
		if last := len(shape) - 1; last >= 0 && shape[last] > n {
			start := make([]int, len(shape))
			stop := append([]int{}, shape...)
			stop[last] = n
			strides := make([]int, len(shape))
			for i := range strides {
				strides[i] = 1
			}
			sliced, err := m.b.Slice(logits, start, stop, strides, m.s)
			if err != nil {
				return 0, fmt.Errorf("inkling2: argmax unpadded slice: %w", err)
			}
			logits = sliced
			defer logits.Free()
		}
	}
	idx, err := m.b.ArgMax(logits, false, m.s)
	if err != nil {
		return 0, fmt.Errorf("inkling2: argmax: %w", err)
	}
	defer idx.Free()
	data, err := idx.Uint32Data()
	if err != nil {
		return 0, fmt.Errorf("inkling2: read argmax: %w", err)
	}
	if len(data) == 0 {
		return 0, fmt.Errorf("inkling2: argmax returned no data")
	}
	return int(data[0]), nil
}
