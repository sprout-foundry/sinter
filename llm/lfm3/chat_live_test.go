//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package lfm3

import (
	"context"
	"image/png"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/llm/vision"
)

// TestLFM3ChatTemplateLive checks that sinter's LFM3 chat template
// tokenizes to the same ids as the checkpoint's Jinja template, in both
// thinking modes.
func TestLFM3ChatTemplateLive(t *testing.T) {
	dir := liveModelDir(t)
	tok, err := llm.LoadTokenizer(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatalf("LoadTokenizer: %v", err)
	}
	msgs := []llm.ChatMessage{{Role: "user", Content: "What is the capital of France?"}}

	// The reference dump was produced with enable_thinking (the template
	// default): the prompt ends in an open <think>.
	wantOn := npzInt64(t, filepath.Join(refDir(), "ref_text.npz"), "input_ids")
	gotOn := tok.Encode(tok.FormatChatThinking(msgs, true))
	if !reflect.DeepEqual(gotOn, wantOn) {
		t.Fatalf("thinking-on ids differ:\n got %v\nwant %v", gotOn, wantOn)
	}

	// Thinking off closes the think block right after the open tag.
	wantOff := append(append([]int{}, wantOn...), tok.IDOf("</think>"))
	gotOff := tok.Encode(tok.FormatChat(msgs))
	if !reflect.DeepEqual(gotOff, wantOff) {
		t.Errorf("thinking-off ids differ:\n got %v\nwant %v", gotOff, wantOff)
	}
	t.Logf("thinking off: %q", tok.Decode(gotOff))
	t.Logf("thinking on:  %q", tok.Decode(gotOn))

	// A system message and a past assistant turn follow the template's
	// shape: the system turn is a normal turn, the assistant turn opens
	// with an empty think block.
	two := tok.Encode(tok.FormatChat([]llm.ChatMessage{
		{Role: "system", Content: "Be brief."},
		{Role: "user", Content: "Hi"},
		{Role: "assistant", Content: "Hello."},
		{Role: "user", Content: "Bye"},
	}))
	t.Logf("multi-turn: %q", tok.Decode(two))
}

// TestLFM3GenerateLive drives the whole engine the way a caller does:
// llm.NewModel, FormatChat, greedy GenerateText. With the thinking-off cue
// the model answers directly.
func TestLFM3GenerateLive(t *testing.T) {
	m, err := llm.NewModel(liveModelDir(t))
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	defer m.Close()
	prompt := m.FormatChatForModel([]llm.ChatMessage{{Role: "user", Content: "What is the capital of France? Answer in one word."}})
	cfg := llm.DefaultGenerateConfig()
	cfg.Temperature = 0
	cfg.MaxTokens = 8
	out, err := m.GenerateText(context.Background(), prompt, cfg)
	if err != nil {
		t.Fatalf("GenerateText: %v", err)
	}
	t.Logf("thinking off -> %q", out)
	if !strings.Contains(strings.ToLower(out), "paris") {
		t.Errorf("expected Paris in %q", out)
	}
	if strings.Contains(out, "<think>") || strings.Contains(out, "</think>") {
		t.Errorf("think markers leaked into output: %q", out)
	}
}

// TestLFM3GenerateImageLive runs an image prompt through the engine:
// preprocessing, marker expansion, the vision tower and generation.
func TestLFM3GenerateImageLive(t *testing.T) {
	dir := liveModelDir(t)
	m, err := llm.NewModel(dir)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	defer m.Close()

	f, err := os.Open(filepath.Join("..", "vision", "testdata", "src_96.png"))
	if err != nil {
		t.Skipf("fixture: %v", err)
	}
	defer f.Close()
	src, err := png.Decode(f)
	if err != nil {
		t.Fatalf("decode png: %v", err)
	}
	b := src.Bounds()
	img := &vision.Image{Width: b.Dx(), Height: b.Dy(), Pixels: make([]uint8, 0, b.Dx()*b.Dy()*3)}
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			r, g, bl, _ := src.At(x, y).RGBA()
			img.Pixels = append(img.Pixels, uint8(r>>8), uint8(g>>8), uint8(bl>>8))
		}
	}
	pix, err := m.PreprocessImage(img, 0)
	if err != nil {
		t.Fatalf("PreprocessImage: %v", err)
	}
	// The reference processor resizes 96x96 up to the 256x256 floor.
	if pix.GridTHW != [3]int{1, 16, 16} {
		t.Errorf("grid %v, want [1 16 16]", pix.GridTHW)
	}

	marker := m.ImageMarker()
	if marker != "<|vision_start|><|image|><|vision_end|>" {
		t.Errorf("marker %q", marker)
	}
	text := " Describe this image in one sentence."
	prompt := m.FormatChatForModel([]llm.ChatMessage{{Role: "user", Content: marker + text}})

	cfg := llm.DefaultGenerateConfig()
	cfg.Temperature = 0
	cfg.MaxTokens = 24
	var sb strings.Builder
	err = m.GenerateMultimodal(context.Background(), prompt, []llm.ImagePart{{Pixels: pix}}, cfg, func(id int) {
		sb.WriteString(m.DecodeToken(id))
	})
	if err != nil {
		t.Fatalf("GenerateMultimodal: %v", err)
	}
	t.Logf("image -> %q", sb.String())
	if sb.Len() == 0 {
		t.Error("no output")
	}
}
