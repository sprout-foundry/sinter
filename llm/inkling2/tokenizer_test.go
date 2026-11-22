//go:build cgo && darwin && arm64

package inkling2

import (
	"path/filepath"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestTokenizerEncode checks the checkpoint's tokenizer loads and round-trips
// plain text through the generic BPE path.
func TestTokenizerEncode(t *testing.T) {
	dir := modelDir(t)
	tok, err := llm.LoadTokenizer(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatalf("NewTokenizer: %v", err)
	}

	text := "Hello, world!"
	ids := tok.Encode(text)
	if len(ids) == 0 {
		t.Fatal("Encode returned no tokens")
	}
	back := tok.Decode(ids)
	t.Logf("%q -> %v -> %q", text, ids, back)
	if back != text {
		t.Errorf("round trip = %q, want %q", back, text)
	}
}
