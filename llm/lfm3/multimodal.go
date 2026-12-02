//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package lfm3

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/llm/vision"
	"github.com/sprout-foundry/sinter/tensor"
)

// ImageTokens reports how many language tokens one image produces: one per
// merge block. GridTHW is the patch grid; the temporal axis is 1 for stills.
func (m *Model) ImageTokens(gridTHW [3]int) int {
	return (gridTHW[1] / m.visionMerge) * (gridTHW[2] / m.visionMerge)
}

// ImageMarkerToken is the placeholder the chat template writes once per
// image; the engine expands it to the image's token count. Zero when the
// checkpoint has no vision tower (text-only LFM3).
func (m *Model) ImageMarkerToken() int {
	if m.vision == nil {
		return 0
	}
	return m.cfg.ImageTokenID
}

// ImageMarkerText is what the chat template emits for one image.
func (m *Model) ImageMarkerText() string {
	if m.vision == nil {
		return ""
	}
	return "<|vision_start|><|image|><|vision_end|>"
}

// SetPositionDelta is a no-op: the reference scatters vision features into
// the embedding rows without touching position ids, so text after an image
// keeps ordinary 1-D positions.
func (m *Model) SetPositionDelta(delta int) {}

// ForwardPrefillImages prefills a prompt containing images. After the
// embedding lookup, each image span's rows are replaced by the vision
// tower's merged features.
func (m *Model) VisionReady() bool { return m.vision != nil }

func (m *Model) ForwardPrefillImages(ids tensor.Array, seqLen int, images []llm.ImageInput, pixels []*vision.Pixels, cache *llm.KVCache) ([]float32, int, error) {
	if len(images) == 0 {
		logits, err := m.ForwardPrefill(ids, seqLen, cache)
		return logits, 0, err
	}
	if !m.VisionReady() {
		return nil, 0, fmt.Errorf("lfm3: model has no vision tower")
	}
	if len(pixels) != len(images) {
		return nil, 0, fmt.Errorf("lfm3: %d image spans but %d images", len(images), len(pixels))
	}
	features, err := m.encodeImages(pixels)
	if err != nil {
		return nil, 0, err
	}
	m.imgFeatures = features
	m.imgSpans = images
	defer func() {
		m.imgFeatures = nil
		m.imgSpans = nil
		features.Free()
	}()
	logits, err := m.prefill(ids, seqLen, 0, cache)
	return logits, 0, err
}

// spliceImages returns h with each image span's rows replaced by the
// corresponding slice of the encoded features. h is [1, seqLen, hidden].
func (m *Model) spliceImages(h tensor.Array, seqLen int) (tensor.Array, error) {
	b, s := m.backend, m.stream
	hidden := m.cfg.HiddenSize

	rows := 0
	for i, span := range m.imgSpans {
		n := m.ImageTokens(span.GridTHW)
		if n <= 0 {
			return nil, fmt.Errorf("lfm3: image %d has no tokens", i)
		}
		if span.Start < 0 || span.Start+n > seqLen {
			return nil, fmt.Errorf("lfm3: image %d span [%d,%d) outside prompt of %d tokens", i, span.Start, span.Start+n, seqLen)
		}
		rows += n
	}
	if shape := m.imgFeatures.Shape(); len(shape) != 3 || shape[1] != rows || shape[2] != hidden {
		return nil, fmt.Errorf("lfm3: image features shape %v do not match %d rows of %d", shape, rows, hidden)
	}

	pieces := make([]tensor.Array, 0, 2*len(m.imgSpans)+1)
	defer func() {
		for _, p := range pieces {
			p.Free()
		}
	}()
	slice := func(a tensor.Array, from, to int) (tensor.Array, error) {
		return b.Slice(a, []int{0, from, 0}, []int{1, to, hidden}, []int{1, 1, 1}, s)
	}
	cursor, featCursor := 0, 0
	for _, span := range m.imgSpans {
		if span.Start > cursor {
			text, err := slice(h, cursor, span.Start)
			if err != nil {
				return nil, fmt.Errorf("lfm3: slice text before image: %w", err)
			}
			pieces = append(pieces, text)
		}
		n := m.ImageTokens(span.GridTHW)
		img, err := slice(m.imgFeatures, featCursor, featCursor+n)
		if err != nil {
			return nil, fmt.Errorf("lfm3: slice image features: %w", err)
		}
		pieces = append(pieces, img)
		featCursor += n
		cursor = span.Start + n
	}
	if cursor < seqLen {
		text, err := slice(h, cursor, seqLen)
		if err != nil {
			return nil, fmt.Errorf("lfm3: slice trailing text: %w", err)
		}
		pieces = append(pieces, text)
	}
	out, err := b.ConcatenateAxis(pieces, 1, s)
	if err != nil {
		return nil, fmt.Errorf("lfm3: splice image features: %w", err)
	}
	return out, nil
}
