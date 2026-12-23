//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package llm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestRemoteRenderChatThinkingCue(t *testing.T) {
	msgs := []ChatMessage{{Role: "user", Content: "hi"}}

	off := remoteRenderChat(msgs, false)
	if !strings.HasSuffix(off, "<|im_start|>assistant\n<think>\n\n</think>\n\n") {
		t.Fatalf("thinking off should end with the closed empty block, got %q", off)
	}
	if promptOpensThink(off) {
		t.Fatal("closed cue reported as open")
	}

	on := remoteRenderChat(msgs, true)
	if !strings.HasSuffix(on, "<|im_start|>assistant\n<think>\n") {
		t.Fatalf("thinking on should end with an open block, got %q", on)
	}
	if !promptOpensThink(on) {
		t.Fatal("open cue not detected")
	}
}

func TestRemoteFormatChatDefaultsToThinkingOff(t *testing.T) {
	m := &Model{remote: &remoteClient{}}
	msgs := []ChatMessage{{Role: "user", Content: "hi"}}
	for name, got := range map[string]string{
		"FormatChat":         m.FormatChat(msgs),
		"FormatChatForModel": m.FormatChatForModel(msgs),
		"FormatChatThinking": m.FormatChatThinking(msgs, false),
	} {
		if promptOpensThink(got) {
			t.Errorf("%s opened a thinking block: %q", name, got)
		}
	}
	if !promptOpensThink(m.FormatChatThinking(msgs, true)) {
		t.Error("FormatChatThinking(true) did not open a thinking block")
	}
}

func TestApplyPresencePenalty(t *testing.T) {
	logits := []float32{2, -1, 0.5, 3}
	applyPresencePenalty(logits, []int{0, 1, 1, 1, 9, -1}, 1.5)
	want := []float32{0.5, -2.5, 0.5, 3}
	for i := range want {
		if logits[i] != want[i] {
			t.Fatalf("logits = %v, want %v", logits, want)
		}
	}
}

func TestRemoteDecodeTokenCachesSuccessOnly(t *testing.T) {
	var calls, failing atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if failing.Load() != 0 {
			http.Error(w, "busy", http.StatusServiceUnavailable)
			return
		}
		var req detokenizeRequest
		_ = json.NewDecoder(r.Body).Decode(&req)
		_ = json.NewEncoder(w).Encode(map[string]string{"content": strings.Repeat("x", req.Tokens[0])})
	}))
	defer srv.Close()
	rc := &remoteClient{baseURL: srv.URL, http: srv.Client()}

	failing.Store(1)
	if got := rc.remoteDecodeToken(2); got != "" {
		t.Fatalf("failed decode = %q, want empty", got)
	}
	failing.Store(0)
	for i := 0; i < 5; i++ {
		if got := rc.remoteDecodeToken(2); got != "xx" {
			t.Fatalf("decode = %q, want xx", got)
		}
	}
	if n := calls.Load(); n != 2 {
		t.Fatalf("server calls = %d, want 2 (one failure, then one cached success)", n)
	}
}

func TestRemoteGenerateSendsPenaltiesAndTracksThinkCue(t *testing.T) {
	for _, tc := range []struct {
		name          string
		prompt        string
		wantReasoning string
	}{
		{"open cue", "<|im_start|>assistant\n<think>\n", "plan"},
		{"closed cue", "<|im_start|>assistant\n<think>\n\n</think>\n\n", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got completionRequest
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/completion" {
					http.NotFound(w, r)
					return
				}
				_ = json.NewDecoder(r.Body).Decode(&got)
				w.Header().Set("Content-Type", "text/event-stream")
				for _, c := range []string{"plan", "</think>", "answer"} {
					b, _ := json.Marshal(completionChunk{Content: c, Tokens: []int{1}})
					_, _ = w.Write([]byte("data: " + string(b) + "\n\n"))
				}
				_, _ = w.Write([]byte(`data: {"content":"","stop":true}` + "\n\n"))
			}))
			defer srv.Close()
			rc := &remoteClient{baseURL: srv.URL, http: srv.Client()}

			var reasoning strings.Builder
			cfg := GenerateConfig{MaxTokens: 8, PresencePenalty: 1.25, ReasoningFn: func(s string) { reasoning.WriteString(s) }}
			if err := rc.remoteGenerate(context.Background(), tc.prompt, cfg, nil); err != nil {
				t.Fatal(err)
			}
			if got.PresencePenalty != 1.25 || got.RepeatLastN != repetitionPenaltyWindowTokens {
				t.Fatalf("request penalties = presence %v, last_n %d", got.PresencePenalty, got.RepeatLastN)
			}
			if reasoning.String() != tc.wantReasoning {
				t.Fatalf("reasoning = %q, want %q", reasoning.String(), tc.wantReasoning)
			}
		})
	}
}
