//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/llm/vision"
	"github.com/sprout-foundry/sinter/tensor"
)

// ImageTokens reports how many feature tokens one image produces: one per
// merge block. GridTHW is the patch grid (temporal, height, width) in
// patchSize-pixel units; the temporal axis is always 1 for stills.
func (m *Model) ImageTokens(gridTHW [3]int) int {
	merge := m.visionMerge()
	return (gridTHW[1] / merge) * (gridTHW[2] / merge)
}

// visionMerge is the tower's adapter merge size, with a fallback for a
// config that omits it.
func (m *Model) visionMerge() int {
	if m.cfg.Vision != nil && m.cfg.Vision.MergeSize > 0 {
		return m.cfg.Vision.MergeSize
	}
	return 2
}

// SetPositionDelta is a no-op: inkling2 keeps ordinary 1-D positions after
// an image (the reference splices features into the embedding rows without
// touching position ids).
func (m *Model) SetPositionDelta(delta int) {}

func (m *Model) VisionReady() bool { return m.vision != nil }

// ImageMarkerToken is the placeholder the prompt writes once per image;
// the engine expands it to the image's token count. Model.ImageMarker
// spells it as <|unused_N|>, which the chat template carries inside the
// message's text part. Zero when the checkpoint has no vision tower.
func (m *Model) ImageMarkerToken() int {
	if m.vision == nil || m.cfg.Vision == nil {
		return 0
	}
	return m.cfg.Vision.ImageTokenID
}

// ForwardPrefillImages prefills a prompt containing images. The image token
// spans are marked by ImageTokenID placeholders; after the embed norm their
// rows are replaced with the vision tower's merged features, which bypass
// the embed norm exactly as the reference does.
func (m *Model) ForwardPrefillImages(ids tensor.Array, seqLen int, images []llm.ImageInput, pixels []*vision.Pixels, cache *llm.KVCache) ([]float32, int, error) {
	if len(images) == 0 {
		logits, err := m.ForwardPrefill(ids, seqLen, cache)
		return logits, 0, err
	}
	if !m.VisionReady() {
		return nil, 0, fmt.Errorf("inkling2: model has no vision tower")
	}
	if len(pixels) != len(images) {
		return nil, 0, fmt.Errorf("inkling2: %d image spans but %d images", len(images), len(pixels))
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
	if err != nil {
		return nil, 0, err
	}
	return logits, 0, nil
}

// encodeImages runs the tower over each image and concatenates the merged
// feature rows in prompt order as [1, totalTokens, textHidden].
func (m *Model) encodeImages(pixels []*vision.Pixels) (tensor.Array, error) {
	parts := make([]tensor.Array, 0, len(pixels))
	total := 0
	for i, px := range pixels {
		if px == nil || len(px.Data) == 0 {
			return nil, fmt.Errorf("inkling2: image %d has no pixels", i)
		}
		gridH, gridW := px.GridTHW[1], px.GridTHW[2]
		p := m.cfg.Vision.PatchSize
		c := m.cfg.Vision.NumChannels
		n := gridH * gridW
		if len(px.Data) != n*p*p*c {
			return nil, fmt.Errorf("inkling2: image %d has %d values, want %d (%dx%d patches of %d)", i, len(px.Data), n*p*p*c, gridH, gridW, p*p*c)
		}
		patches, err := m.b.NewArrayFromFloat32(px.Data, []int{n, p * p * c})
		if err != nil {
			return nil, err
		}
		defer patches.Free()
		feat, err := m.visionForward(m.vision, patches, gridH, gridW)
		if err != nil {
			return nil, fmt.Errorf("inkling2: image %d: %w", i, err)
		}
		defer feat.Free()
		// [numBlocks, textHidden] -> [1, numBlocks, textHidden]; the tower
		// may already return the 3-D form.
		feat3 := feat
		if len(feat.Shape()) == 2 {
			feat3, err = m.b.Reshape(feat, []int{1, feat.Shape()[0], feat.Shape()[1]}, m.s)
			if err != nil {
				return nil, err
			}
			defer feat3.Free()
		}
		parts = append(parts, m.b.RetainArray(feat3))
		total += feat3.Shape()[1]
	}
	if len(parts) == 1 {
		defer parts[0].Free()
		return m.b.RetainArray(parts[0]), nil
	}
	out, err := m.b.ConcatenateAxis(parts, 1, m.s)
	for _, p := range parts {
		p.Free()
	}
	if err != nil {
		return nil, fmt.Errorf("inkling2: concatenate image features: %w", err)
	}
	return out, nil
}

// spliceImageFeatures returns h with each image span's rows replaced by the
// vision tower's output for that image. h is [1, seqLen, hidden]; the
// features are [1, totalImageTokens, hidden] in prompt order.
func (m *Model) spliceImageFeatures(h tensor.Array, seqLen int) (tensor.Array, error) {
	b, s := m.b, m.s
	hidden := m.cfg.HiddenSize

	if len(m.imgSpans) == 0 {
		return nil, fmt.Errorf("inkling2: image features present but no spans")
	}
	featureRows := 0
	for i, span := range m.imgSpans {
		want := m.ImageTokens(span.GridTHW)
		if want <= 0 {
			return nil, fmt.Errorf("inkling2: image %d has no tokens", i)
		}
		if span.Start < 0 || span.Start+want > seqLen {
			return nil, fmt.Errorf("inkling2: image %d span [%d,%d) outside prompt of %d tokens", i, span.Start, span.Start+want, seqLen)
		}
		featureRows += want
	}
	if shape := m.imgFeatures.Shape(); len(shape) != 3 || shape[1] != featureRows || shape[2] != hidden {
		return nil, fmt.Errorf("inkling2: image features shape %v does not match %d rows of %d", shape, featureRows, hidden)
	}

	pieces := make([]tensor.Array, 0, 2*len(m.imgSpans)+1)
	freed := make([]tensor.Array, 0, len(pieces))
	defer func() {
		for _, p := range freed {
			p.Free()
		}
	}()

	cursor := 0
	featCursor := 0
	for _, span := range m.imgSpans {
		if span.Start > cursor {
			text, err := b.Slice(h, []int{0, cursor, 0}, []int{1, span.Start, hidden}, []int{1, 1, 1}, s)
			if err != nil {
				return nil, fmt.Errorf("inkling2: slice text before image: %w", err)
			}
			pieces = append(pieces, text)
			freed = append(freed, text)
		}
		n := m.ImageTokens(span.GridTHW)
		img, err := b.Slice(m.imgFeatures, []int{0, featCursor, 0}, []int{1, featCursor + n, hidden}, []int{1, 1, 1}, s)
		if err != nil {
			return nil, fmt.Errorf("inkling2: slice image features: %w", err)
		}
		pieces = append(pieces, img)
		freed = append(freed, img)
		featCursor += n
		cursor = span.Start + n
	}
	if cursor < seqLen {
		text, err := b.Slice(h, []int{0, cursor, 0}, []int{1, seqLen, hidden}, []int{1, 1, 1}, s)
		if err != nil {
			return nil, fmt.Errorf("inkling2: slice trailing text: %w", err)
		}
		pieces = append(pieces, text)
		freed = append(freed, text)
	}
	out, err := b.ConcatenateAxis(pieces, 1, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: splice image features: %w", err)
	}
	return out, nil
}
