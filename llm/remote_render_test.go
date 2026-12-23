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

var contractTurn1 = []ChatMessage{
	{Role: "system", Content: "SYS"},
	{Role: "user", Content: "list files"},
	{Role: "assistant", Content: "Let me look.\n\n<tool_call>\n<function=ls>\n</function>\n</tool_call>"},
	{Role: "user", Content: "<tool_response>\na.go\n</tool_response>"},
}

type renderFunc func(msgs []ChatMessage, addGenerationPrompt, enableThinking bool) string

// checkRenderContract asserts what every chat renderer must guarantee to
// its callers: the history alone is a prefix of the full prompt, thinking
// off never opens a thinking block, and a generated reply re-renders
// exactly as it was generated so the KV cache prefix survives the turn.
func checkRenderContract(t *testing.T, render renderFunc) {
	t.Helper()
	full := render(contractTurn1, true, false)
	if body := render(contractTurn1, false, false); !strings.HasPrefix(full, body) {
		t.Errorf("history is not a prefix of the prompt\nhistory=%q\nprompt=%q", body, full)
	}
	if promptOpensThink(full) {
		t.Errorf("thinking off opened a thinking block: %q", full)
	}
	turn2 := append(append([]ChatMessage(nil), contractTurn1...),
		ChatMessage{Role: "assistant", Content: "A1"},
		ChatMessage{Role: "user", Content: "next"})
	if next := render(turn2, true, false); !strings.HasPrefix(next, full+"A1") {
		t.Errorf("reply does not re-render as generated\nturn1+reply=%q\nturn2=%q", full+"A1", next)
	}
	if on := render(contractTurn1, true, true); promptOpensThink(on) {
		if !strings.HasPrefix(on, render(contractTurn1, false, true)) {
			t.Errorf("thinking on: history is not a prefix of the prompt: %q", on)
		}
	}
}

func nativeQwenRender(msgs []ChatMessage, addGenerationPrompt, _ bool) string {
	if addGenerationPrompt {
		return (&Tokenizer{}).FormatChat(msgs)
	}
	return (&Tokenizer{}).FormatChatPrefix(msgs)
}

func TestRenderContractNativeQwen(t *testing.T) { checkRenderContract(t, nativeQwenRender) }

func TestRenderContractRemoteBuiltin(t *testing.T) {
	checkRenderContract(t, remoteRenderChatBuiltin)
	if !promptOpensThink(remoteRenderChatBuiltin(contractTurn1, true, true)) {
		t.Error("thinking on did not open a thinking block")
	}
}

func liveRemoteClient(t *testing.T) *remoteClient {
	t.Helper()
	u := remoteBaseURL()
	if !remoteServerUp(u) {
		t.Skip("no llama.cpp server reachable")
	}
	rc := &remoteClient{baseURL: u, http: remoteHTTPClient()}
	if _, err := rc.applyTemplate(contractTurn1, true, false); err != nil {
		t.Skipf("server cannot render its template: %v", err)
	}
	return rc
}

func TestRenderContractLiveServer(t *testing.T) {
	checkRenderContract(t, liveRemoteClient(t).renderChat)
}

// The built-in format must stay in step with the reference template of
// the family it imitates, or a server without /apply-template drifts.
func TestRenderParityNativeQwenMatchesServerTemplate(t *testing.T) {
	rc := liveRemoteClient(t)
	if !strings.Contains(strings.ToLower(RemoteServedModel()), "qwen") {
		t.Skip("server is not serving a Qwen model")
	}
	for _, add := range []bool{true, false} {
		if got, want := nativeQwenRender(contractTurn1, add, false), rc.renderChat(contractTurn1, add, false); got != want {
			t.Errorf("addGenerationPrompt=%v\nnative=%q\nserver=%q", add, got, want)
		}
	}
}

func TestRemoteRenderUsesServerTemplate(t *testing.T) {
	var calls atomic.Int32
	var last applyTemplateRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		_ = json.NewDecoder(r.Body).Decode(&last)
		_ = json.NewEncoder(w).Encode(map[string]string{"prompt": "SERVER"})
	}))
	defer srv.Close()
	m := &Model{remote: &remoteClient{baseURL: srv.URL, http: srv.Client()}}

	if got := m.FormatChatThinking(contractTurn1, true); got != "SERVER" {
		t.Fatalf("FormatChatThinking = %q, want the server rendering", got)
	}
	if !last.AddGenerationPrompt || last.ChatTemplateKwargs["enable_thinking"] != true || len(last.Messages) != len(contractTurn1) {
		t.Fatalf("request = %+v", last)
	}
	_ = m.FormatChatPrefix(contractTurn1)
	if last.AddGenerationPrompt || last.ChatTemplateKwargs["enable_thinking"] != false {
		t.Fatalf("prefix request = %+v", last)
	}
	for name, render := range map[string]func([]ChatMessage) string{
		"FormatChat": m.FormatChat, "FormatChatForModel": m.FormatChatForModel,
	} {
		_ = render(contractTurn1)
		if !last.AddGenerationPrompt || last.ChatTemplateKwargs["enable_thinking"] != false {
			t.Fatalf("%s request = %+v", name, last)
		}
	}
}

func TestRemoteRenderFallsBackWithoutServerTemplate(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		http.NotFound(w, r)
	}))
	defer srv.Close()
	rc := &remoteClient{baseURL: srv.URL, http: srv.Client()}

	for i := 0; i < 3; i++ {
		if got, want := rc.renderChat(contractTurn1, true, false), remoteRenderChatBuiltin(contractTurn1, true, false); got != want {
			t.Fatalf("fallback = %q, want built-in %q", got, want)
		}
	}
	if n := calls.Load(); n != 1 {
		t.Fatalf("server asked %d times, want once", n)
	}
}

func TestRemoteRenderTransientErrorIsNotRemembered(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) == 1 {
			http.Error(w, "loading", http.StatusServiceUnavailable)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]string{"prompt": "SERVER"})
	}))
	defer srv.Close()
	rc := &remoteClient{baseURL: srv.URL, http: srv.Client()}

	_ = rc.renderChat(contractTurn1, true, false)
	if got := rc.renderChat(contractTurn1, true, false); got != "SERVER" {
		t.Fatalf("after a transient error, render = %q, want the server rendering", got)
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
				_, _ = w.Write([]byte(`data: {"content":"","stop":true,"timings":{"cache_n":90,"prompt_n":10,"prompt_ms":12.5,"predicted_n":3,"predicted_ms":30}}` + "\n\n"))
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
			m := &Model{remote: rc}
			stats, ok := m.LastGenerationStats()
			want := GenerationStats{PromptTokens: 10, CachedTokens: 90, PromptMs: 12, GeneratedTokens: 3, DecodeMs: 30}
			if !ok || stats != want || m.LastPromptMs() != 12 {
				t.Fatalf("stats = %+v (ok %v, LastPromptMs %d), want %+v", stats, ok, m.LastPromptMs(), want)
			}
			if reasoning.String() != tc.wantReasoning {
				t.Fatalf("reasoning = %q, want %q", reasoning.String(), tc.wantReasoning)
			}
		})
	}
}
