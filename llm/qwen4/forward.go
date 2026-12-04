//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// prefillChunkSize bounds the sequence length of one prefill pass. Peak
// memory scales with it; past 512 the savings flatten while the per-chunk
// dispatch overhead keeps growing.
const prefillChunkSize = 512

func (m *Model) ForwardPrefill(ids tensor.Array, seqLen int, cache *llm.KVCache) ([]float32, error) {
	logits, err := m.prefillInternal(ids, seqLen, 0, cache)
	if err != nil {
		return nil, err
	}
	defer logits.Free()
	return m.logitsToFloat32(logits)
}

func (m *Model) ForwardPrefillFrom(ids tensor.Array, seqLen, startPos int, cache *llm.KVCache) ([]float32, error) {
	logits, err := m.prefillInternal(ids, seqLen, startPos, cache)
	if err != nil {
		return nil, err
	}
	defer logits.Free()
	return m.logitsToFloat32(logits)
}

func (m *Model) prefillInternal(ids tensor.Array, seqLen, startPos int, cache *llm.KVCache) (tensor.Array, error) {
	if seqLen <= prefillChunkSize || cache == nil {
		return m.prefillChunk(ids, seqLen, startPos, cache, true)
	}
	s := m.s
	idsShape := ids.Shape()

	for processed := 0; processed+prefillChunkSize < seqLen; processed += prefillChunkSize {
		chunkIDs, err := m.b.Slice(ids, []int{0, processed}, []int{idsShape[0], processed + prefillChunkSize}, []int{1, 1}, s)
		if err != nil {
			return nil, fmt.Errorf("prefill chunk slice at %d: %w", processed, err)
		}
		_, err = m.prefillChunk(chunkIDs, prefillChunkSize, startPos+processed, cache, false)
		chunkIDs.Free()
		if err != nil {
			return nil, fmt.Errorf("prefill chunk at %d: %w", processed, err)
		}
		if err := m.b.ClearCache(); err != nil {
			return nil, fmt.Errorf("prefill chunk at %d: clear cache: %w", processed, err)
		}
	}

	lastStart := ((seqLen - 1) / prefillChunkSize) * prefillChunkSize
	lastLen := seqLen - lastStart
	lastIDs, err := m.b.Slice(ids, []int{0, lastStart}, []int{idsShape[0], seqLen}, []int{1, 1}, s)
	if err != nil {
		return nil, fmt.Errorf("last chunk slice: %w", err)
	}
	defer lastIDs.Free()
	return m.prefillChunk(lastIDs, lastLen, startPos+lastStart, cache, true)
}

// prefillChunk runs every layer over one chunk of tokens. Cache-building
// chunks skip the vocabulary projection.
func (m *Model) prefillChunk(ids tensor.Array, seqLen, startPos int, cache *llm.KVCache, needLogits bool) (tensor.Array, error) {
	idsData, err := tokenIDs(ids)
	if err != nil {
		return nil, fmt.Errorf("prefill token ids: %w", err)
	}
	hyper, err := m.embed(ids)
	if err != nil {
		return nil, err
	}
	defer func() { freeArr(hyper) }()
	if m.imgFeatures != nil {
		spliced, serr := m.spliceImageFeatures(hyper, seqLen)
		if serr != nil {
			return nil, serr
		}
		freeArr(hyper)
		hyper = spliced
	}

	for i := range m.w.layers {
		out, err := m.forwardLayer(hyper, &m.w.layers[i], i, idsData, startPos, cache)
		if err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		freeArr(hyper)
		hyper = out
	}

	if cache != nil {
		if err := cache.FlushPending(); err != nil {
			return nil, fmt.Errorf("flush kv cache: %w", err)
		}
	}
	if err := m.setLastHidden(hyper, seqLen); err != nil {
		return nil, err
	}
	if cache != nil {
		cache.SetLastHidden(m.b.RetainArray(m.lastHidden))
	}

	if !needLogits {
		if err := m.s.Synchronize(); err != nil {
			return nil, fmt.Errorf("synchronize: %w", err)
		}
		return nil, nil
	}
	logits, err := m.computeLogitsLast(hyper, seqLen)
	if err != nil {
		return nil, err
	}
	if err := m.s.Synchronize(); err != nil {
		logits.Free()
		return nil, fmt.Errorf("synchronize: %w", err)
	}
	return logits, nil
}
