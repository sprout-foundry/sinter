//go:build cgo && darwin && arm64

package inkling2

import (
	"context"
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestEngineGenerate runs the engine's public generation path end to end:
// tokenize, prefill, then decode with the KV cache.
func TestEngineGenerate(t *testing.T) {
	dir := modelDir(t)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	m, err := llm.NewModel(dir)
	if err != nil {
		t.Fatalf("llm.NewModel: %v", err)
	}
	defer m.Close()

	cfg := llm.GenerateConfig{MaxTokens: 8, Temperature: 0}
	var tokens []int
	err = m.Generate(context.Background(), "The capital of France is", cfg, func(id int) {
		tokens = append(tokens, id)
	})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if len(tokens) == 0 {
		t.Fatal("no tokens generated")
	}
	t.Logf("generated %d tokens: %v", len(tokens), tokens)
}
