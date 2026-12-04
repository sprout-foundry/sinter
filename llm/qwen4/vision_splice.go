//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"encoding/json"
	"fmt"
	"os"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/llm/vision"
	"github.com/sprout-foundry/sinter/tensor"
)

func loadImageTokenID(configPath string) int {
	data, err := os.ReadFile(configPath)
	if err != nil {
		return 0
	}
	var wrapper struct {
		ImageTokenID int `json:"image_token_id"`
	}
	if json.Unmarshal(data, &wrapper) != nil || wrapper.ImageTokenID <= 0 {
		return 248056
	}
	return wrapper.ImageTokenID
}

// VisionReady reports whether the checkpoint loaded a vision tower.
func (m *Model) VisionReady() bool { return m.vision != nil }

// ImageTokens reports how many image placeholder tokens one image expands to.
func (m *Model) ImageTokens(gridTHW [3]int) int {
	if m.visionCfg == nil {
		return 0
	}
	merge := m.visionCfg.SpatialMergeSize
	rows := gridTHW[1] / merge
	cols := gridTHW[2] / merge
	t := gridTHW[0]
	if t == 0 {
		t = 1
	}
	return rows * cols * t
}

// SetPositionDelta sets the shift applied to decode positions after a prompt
// that contained images.
func (m *Model) SetPositionDelta(delta int) { m.posDelta = delta }

// ForwardPrefillImages prefills a prompt whose image spans carry 3-D rotary
// positions, encoding the images first. The plain prefill is used when the
// prompt has no images.
func (m *Model) ForwardPrefillImages(ids tensor.Array, seqLen int, images []llm.ImageInput, pixels []*vision.Pixels, cache *llm.KVCache) ([]float32, int, error) {
	if len(images) == 0 {
		logits, err := m.ForwardPrefill(ids, seqLen, cache)
		return logits, 0, err
	}
	if !m.VisionReady() {
		return nil, 0, fmt.Errorf("qwen4: model has no vision tower")
	}
	if len(pixels) != len(images) {
		return nil, 0, fmt.Errorf("qwen4: %d image spans but %d images", len(images), len(pixels))
	}
	merge := m.visionCfg.SpatialMergeSize
	placeholders := make([]llm.ImagePlaceholder, len(images))
	for i, img := range images {
		placeholders[i] = llm.ImagePlaceholder{Start: img.Start, GridTHW: img.GridTHW}
	}
	t, h, w, advance, err := llm.MRoPEPositions(seqLen, placeholders, merge)
	if err != nil {
		return nil, 0, fmt.Errorf("qwen4: image positions: %w", err)
	}
	if m.mrope == nil {
		// mrope_section describes the rotated slice: head_dim 256 at
		// partial_rotary_factor 0.25 rotates 64 dims, and the sections sum
		// to its 32 frequencies.
		rotated := int(float64(m.cfg.HeadDim) * float64(m.cfg.RopeParameters.PartialRotaryFactor))
		m.mrope, err = llm.NewMRoPE(m.cfg.RopeParameters.MRopeSection, m.cfg.RopeParameters.RopeTheta, rotated)
		if err != nil {
			return nil, 0, fmt.Errorf("qwen4: build mrope: %w", err)
		}
	}
	cos, sin, err := m.mrope.Tables(t, h, w, m.b, m.s)
	if err != nil {
		return nil, 0, fmt.Errorf("qwen4: mrope tables: %w", err)
	}
	defer cos.Free()
	defer sin.Free()

	features, err := m.encodeImages(pixels)
	if err != nil {
		return nil, 0, err
	}
	defer features.Free()
	m.imgFeatures = features
	m.imgSpans = images
	m.setMRoPETables(cos, sin)
	defer func() {
		m.imgFeatures = nil
		m.imgSpans = nil
		m.setMRoPETables(nil, nil)
	}()

	logits, err := m.prefillInternal(ids, seqLen, 0, cache)
	if err != nil {
		return nil, 0, err
	}
	defer logits.Free()
	out, err := m.logitsToFloat32(logits)
	if err != nil {
		return nil, 0, err
	}
	delta := llm.MRoPEDelta(advance, seqLen)
	m.posDelta = delta
	return out, delta, nil
}

func (m *Model) setMRoPETables(cos, sin tensor.Array) {
	for i := range m.w.layers {
		if a := m.w.layers[i].selfAttn; a != nil {
			a.mropeCos, a.mropeSin = cos, sin
		}
	}
}

// encodeImages runs each image through the tower and concatenates the
// results in prompt order: [1, totalImageTokens, hidden].
func (m *Model) encodeImages(pixels []*vision.Pixels) (tensor.Array, error) {
	parts := make([]tensor.Array, 0, len(pixels))
	defer func() { freeAll(parts) }()
	for i, px := range pixels {
		rows := px.GridTHW[0] * px.GridTHW[1] * px.GridTHW[2]
		if rows == 0 || len(px.Data) == 0 {
			return nil, fmt.Errorf("qwen4: image %d has no pixels", i)
		}
		width := len(px.Data) / rows
		patches, err := m.b.NewArrayFromFloat32(px.Data, []int{rows, width})
		if err != nil {
			return nil, fmt.Errorf("qwen4: image %d pixels: %w", i, err)
		}
		out, ferr := m.vision.forward(patches, px.GridTHW, m.b, m.s)
		patches.Free()
		if ferr != nil {
			return nil, fmt.Errorf("qwen4: image %d: %w", i, ferr)
		}
		parts = append(parts, out)
	}
	var feats tensor.Array
	var err error
	if len(parts) == 1 {
		feats, err = m.b.Reshape(parts[0], []int{1, parts[0].Shape()[0], m.cfg.HiddenSize}, m.s)
	} else {
		var flat tensor.Array
		flat, err = m.b.ConcatenateAxis(parts, 0, m.s)
		if err == nil {
			feats, err = m.b.Reshape(flat, []int{1, flat.Shape()[0], m.cfg.HiddenSize}, m.s)
			flat.Free()
		}
	}
	if err != nil {
		return nil, fmt.Errorf("qwen4: image features: %w", err)
	}
	cast, err := m.b.AsType(feats, tensor.BFloat16, m.s)
	feats.Free()
	if err != nil {
		return nil, err
	}
	return cast, nil
}

// spliceImageFeatures returns hyper with each image span's rows replaced by
// the tower's output for that image, tiled across the hc streams like the
// token embeddings were. hyper is [1, seqLen, hc*d]; the features are
// [1, totalImageTokens, d] in prompt order.
func (m *Model) spliceImageFeatures(hyper tensor.Array, seqLen int) (tensor.Array, error) {
	b, s := m.b, m.s
	hc := m.cfg.HCCount
	d := m.cfg.HiddenSize
	width := hc * d

	rows := 0
	for i, span := range m.imgSpans {
		want := m.ImageTokens(span.GridTHW)
		if want <= 0 || span.Start < 0 || span.Start+want > seqLen {
			return nil, fmt.Errorf("qwen4: image %d span [%d,%d) does not fit a prompt of %d tokens", i, span.Start, span.Start+want, seqLen)
		}
		rows += want
	}
	if shape := m.imgFeatures.Shape(); shape[1] != rows || shape[2] != d {
		return nil, fmt.Errorf("qwen4: image features shape %v does not match %d rows of %d", shape, rows, d)
	}

	pieces := make([]tensor.Array, 0, 2*len(m.imgSpans)+1)
	defer func() {
		for _, p := range pieces {
			p.Free()
		}
	}()
	cursor, featCursor := 0, 0
	for _, span := range m.imgSpans {
		if span.Start > cursor {
			text, err := b.Slice(hyper, []int{0, cursor, 0}, []int{1, span.Start, width}, []int{1, 1, 1}, s)
			if err != nil {
				return nil, err
			}
			pieces = append(pieces, text)
		}
		n := m.ImageTokens(span.GridTHW)
		img, err := b.Slice(m.imgFeatures, []int{0, featCursor, 0}, []int{1, featCursor + n, d}, []int{1, 1, 1}, s)
		if err != nil {
			return nil, err
		}
		tiled, err := tileStreams(b, s, img, hc)
		img.Free()
		if err != nil {
			return nil, err
		}
		pieces = append(pieces, tiled)
		featCursor += n
		cursor = span.Start + n
	}
	if cursor < seqLen {
		text, err := b.Slice(hyper, []int{0, cursor, 0}, []int{1, seqLen, width}, []int{1, 1, 1}, s)
		if err != nil {
			return nil, err
		}
		pieces = append(pieces, text)
	}
	return b.ConcatenateAxis(pieces, 1, s)
}
