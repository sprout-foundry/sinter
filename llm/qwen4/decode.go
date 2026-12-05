//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

func (m *Model) ForwardDecode(tokenID int, pos int, cache *llm.KVCache) ([]float32, error) {
	logits, err := m.decodeInternal(int64(tokenID), pos, cache)
	if err != nil {
		return nil, err
	}
	defer logits.Free()
	return m.logitsToFloat32(logits)
}

func (m *Model) ForwardDecodeArgmax(tokenID int, pos int, cache *llm.KVCache) (int, error) {
	logits, err := m.decodeInternal(int64(tokenID), pos, cache)
	if err != nil {
		return 0, err
	}
	defer logits.Free()
	return m.logitsToArgmax(logits)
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
		return nil, fmt.Errorf("argmax: %w", err)
	}
	idx64, err := m.b.AsType(idx, tensor.Int64, m.s)
	idx.Free()
	if err != nil {
		return nil, fmt.Errorf("argmax cast: %w", err)
	}
	next, err := m.b.Reshape(idx64, []int{1, 1}, m.s)
	idx64.Free()
	if err != nil {
		return nil, fmt.Errorf("argmax reshape: %w", err)
	}
	if err := next.AsyncEval(); err != nil {
		next.Free()
		return nil, fmt.Errorf("async eval: %w", err)
	}
	return next, nil
}

// decodeLogitsArray runs one token through the decoder and returns its
// logits, still on the device.
func (m *Model) decodeLogitsArray(ids tensor.Array, pos int, cache *llm.KVCache) (tensor.Array, error) {
	hyper, err := m.embed(ids)
	if err != nil {
		return nil, err
	}
	defer freeArr(hyper)
	idsArr, err := m.b.AsType(ids, tensor.Int64, m.s)
	if err != nil {
		return nil, fmt.Errorf("ids cast: %w", err)
	}
	defer idsArr.Free()
	flat, err := m.b.Reshape(idsArr, []int{1}, m.s)
	if err != nil {
		return nil, fmt.Errorf("ids reshape: %w", err)
	}
	defer flat.Free()
	idsHost, err := flat.Int64Data()
	if err != nil {
		return nil, fmt.Errorf("ids read: %w", err)
	}
	for i := range m.w.layers {
		out, err := m.forwardLayer(hyper, &m.w.layers[i], i, idsHost, pos, cache)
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
	if err := m.setLastHidden(hyper, 1); err != nil {
		return nil, err
	}
	if cache != nil {
		cache.SetLastHidden(m.b.RetainArray(m.lastHidden))
	}
	return m.computeLogits(m.lastHidden)
}

func (m *Model) decodeInternal(tokenID int64, pos int, cache *llm.KVCache) (tensor.Array, error) {
	idsArr, err := m.b.NewArrayFromInt64([]int64{tokenID}, []int{1, 1})
	if err != nil {
		return nil, fmt.Errorf("create ids: %w", err)
	}
	defer idsArr.Free()
	hyper, err := m.embed(idsArr)
	if err != nil {
		return nil, err
	}
	defer freeArr(hyper)

	for i := range m.w.layers {
		out, err := m.forwardLayer(hyper, &m.w.layers[i], i, []int64{tokenID}, pos, cache)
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
	if err := m.setLastHidden(hyper, 1); err != nil {
		return nil, err
	}
	if cache != nil {
		cache.SetLastHidden(m.b.RetainArray(m.lastHidden))
	}
	return m.computeLogits(m.lastHidden)
}

// computeLogitsLast runs the mixer and head on the chunk's last position.
func (m *Model) computeLogitsLast(hyper tensor.Array, seqLen int) (tensor.Array, error) {
	width := hyper.Shape()[len(hyper.Shape())-1]
	last, err := m.b.Slice(hyper, []int{0, seqLen - 1, 0}, []int{1, seqLen, width}, []int{1, 1, 1}, m.s)
	if err != nil {
		return nil, fmt.Errorf("slice last position: %w", err)
	}
	defer last.Free()
	return m.computeLogits(last)
}

func (m *Model) computeLogits(h tensor.Array) (tensor.Array, error) {
	mixed, _, err := m.w.mixer.forward(h, m.b, m.s)
	if err != nil {
		return nil, fmt.Errorf("hyper_connection_mixer: %w", err)
	}
	defer mixed.Free()
	if m.w.lmHead != nil {
		return m.w.lmHead.Logits(mixed, m.b, m.s)
	}
	return m.w.embed.Logits(mixed, m.b, m.s)
}

// LastHidden returns the retained hyper state [1,1,hc*d] at the last
// processed position. The caller must not free it.
func (m *Model) LastHidden() tensor.Array { return m.lastHidden }

// LogitsFromHidden applies the mixer and head to a [1,1,hc*d] hyper state,
// as an exact prompt-cache hit needs.
func (m *Model) LogitsFromHidden(h tensor.Array) ([]float32, error) {
	logits, err := m.computeLogits(h)
	if err != nil {
		return nil, err
	}
	defer logits.Free()
	return m.logitsToFloat32(logits)
}

func (m *Model) logitsToFloat32(logits tensor.Array) ([]float32, error) {
	if logits.Dtype() != tensor.Float32 {
		f32, err := m.b.AsType(logits, tensor.Float32, m.s)
		if err != nil {
			return nil, err
		}
		defer f32.Free()
		return f32.Float32Data()
	}
	return logits.Float32Data()
}

func (m *Model) logitsToArgmax(logits tensor.Array) (int, error) {
	idx, err := m.b.ArgMax(logits, false, m.s)
	if err != nil {
		return 0, fmt.Errorf("argmax: %w", err)
	}
	defer idx.Free()
	data, err := idx.Uint32Data()
	if err != nil {
		return 0, fmt.Errorf("read argmax: %w", err)
	}
	if len(data) == 0 {
		return 0, fmt.Errorf("argmax returned no data")
	}
	return int(data[0]), nil
}
