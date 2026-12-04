//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4_test

import (
	"context"
	"os"
	"runtime"
	"strings"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
	_ "github.com/sprout-foundry/sinter/llm/all"
	"github.com/sprout-foundry/sinter/llm/vision"
	"github.com/sprout-foundry/sinter/tensor"
)

// TestImageGenerationLiveModel runs a prompt with a real image through the full engine path
// — vision tower, feature splice, 3-D positions, decode — and checks the
// answer describes the picture.
//
// The prompt is the reference chat template's output for this conversation
// with thinking off: the closed <think></think> cue makes the model answer
// directly, so every token falls outside the block the engine filters.
func TestImageGenerationLiveModel(t *testing.T) {
	dir := os.Getenv("SINTER_VISION_MODEL")
	if dir == "" {
		t.Skip("set SINTER_VISION_MODEL to a qwen4 VL model directory")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if b := tensor.DetectBackend(); b == nil || !b.Available() {
		t.Skip("no GPU backend available")
	}

	m, err := llm.NewModel(dir)
	if err != nil {
		t.Fatalf("load model: %v", err)
	}
	defer m.Close()
	if !m.SupportsImages() {
		t.Fatal("model reports no image support")
	}

	f, err := os.Open("../vision/testdata/src_96.png")
	if err != nil {
		t.Fatalf("open image: %v", err)
	}
	defer f.Close()
	img, err := vision.Decode(f)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	pixels, err := m.PreprocessImage(img, 0)
	if err != nil {
		t.Fatalf("preprocess: %v", err)
	}
	t.Logf("grid %v, %d tokens, resized %dx%d", pixels.GridTHW, pixels.NumTokens(), pixels.ResizedHeight, pixels.ResizedWidth)

	prompt := "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" +
		"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>" +
		"Describe this image in one sentence.<|im_end|>\n" +
		"<|im_start|>assistant\n<think></think>"

	cfg := llm.DefaultGenerateConfig()
	cfg.MaxTokens = 40
	cfg.Temperature = 0
	cfg.PromptLookupMaxDrafts = 0

	var tokens []int
	err = m.GenerateMultimodal(context.Background(), prompt,
		[]llm.ImagePart{{Pixels: pixels}}, cfg,
		func(id int) { tokens = append(tokens, id) })
	if err != nil {
		t.Fatalf("GenerateMultimodal: %v", err)
	}
	text := m.DecodeTokenIDs(tokens)
	t.Logf("%d tokens, answer: %q", len(tokens), text)
	if len(tokens) == 0 {
		t.Fatal("model produced no tokens")
	}

	// The image is vertical colour stripes. A broken image path (wrong
	// features, misaligned positions) produces generic text instead.
	lower := strings.ToLower(text)
	for _, k := range []string{"stripe", "line", "vertical", "color", "colour", "gradient", "rainbow", "pattern"} {
		if strings.Contains(lower, k) {
			return
		}
	}
	t.Fatalf("answer %q does not describe the striped test image", text)
}
