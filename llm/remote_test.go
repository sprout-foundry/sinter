//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package llm

// remote_test.go verifies the remote (llama.cpp server) backend end-to-end.
// It is skipped unless a server is reachable, so it never breaks CI or
// machines without one. Run with a live snap-x-llm server:
//
//	SINTER_LLM_URL=http://127.0.0.1:8399 go test -tags ggml ./llm/ -run Remote -v

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"
)

// TestRemoteGenerate streams a completion from a live llama.cpp server through
// the remote Model, asserting the onToken(tokenID) contract fires and the
// decoded text is sane.
func TestRemoteGenerate(t *testing.T) {
	rc := detectRemoteClient()
	if rc == nil {
		t.Skip("no llama.cpp server reachable; skipping remote test")
	}
	t.Logf("using server at %s", rc.baseURL)

	m := rc.newModel("")
	if m.remote == nil {
		t.Fatal("newModel did not attach remote client")
	}

	// FormatChat on the remote path must not panic (zero-value Tokenizer).
	rendered := m.FormatChat([]ChatMessage{
		{Role: "system", Content: "You are a terse assistant."},
		{Role: "user", Content: "Reply with exactly the word: PONG"},
	})
	if rendered == "" {
		t.Fatal("FormatChat returned empty string")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	var tokenIDs []int
	var text strings.Builder
	err := m.Generate(ctx, rendered, GenerateConfig{
		MaxTokens:   24,
		Temperature: 0,
		TopP:        0.95,
		TopK:        20,
	}, func(id int) {
		tokenIDs = append(tokenIDs, id)
		text.WriteString(m.DecodeToken(id))
	})
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}
	if len(tokenIDs) == 0 {
		t.Fatal("Generate produced no tokens")
	}
	t.Logf("generated %d tokens, %d chars: %q", len(tokenIDs), text.Len(), text.String())

	// TokenizerEncode proxies to the server's /tokenize.
	ids := m.TokenizerEncode("hello world")
	if len(ids) == 0 {
		t.Error("TokenizerEncode returned no ids")
	} else {
		t.Logf("TokenizerEncode(\"hello world\") = %v", ids)
	}

	// ContextLength should reflect the server's n_ctx (or the default cap).
	if cl := m.ContextLength(); cl <= 0 {
		t.Errorf("ContextLength = %d, want > 0", cl)
	} else {
		t.Logf("ContextLength = %d", cl)
	}
}

// TestRemoteDetectSnapdragon exercises the hardware detection path in
// isolation: on this box it should find the running server.
func TestRemoteDetectSnapdragon(t *testing.T) {
	if os.Getenv("SINTER_LLM_URL") == "" && !remoteServerUp(defaultRemoteURL) {
		t.Skip("no server at default URL and SINTER_LLM_URL unset; skipping detection test")
	}
	rc := detectRemoteClient()
	if rc == nil {
		t.Fatal("detectRemoteClient returned nil despite a reachable server")
	}
	if rc.baseURL == "" {
		t.Fatal("remoteClient has empty baseURL")
	}
	t.Logf("detectRemoteClient -> %s", rc.baseURL)
}
