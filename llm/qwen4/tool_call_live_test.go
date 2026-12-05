//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4_test

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"runtime"
	"strings"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/llm/openaisserver"
	"github.com/sprout-foundry/sinter/tensor"
)

// TestToolCallLiveModel sends a tool-equipped request through the OpenAI
// handler with the real model and checks it comes back as a parsed tool
// call. This is the whole usable chain for a Qwen4 agent turn: the native
// template declares the tool inside the system turn, the model answers in
// its XML call format, and the server parses it into OpenAI tool_calls.
func TestToolCallLiveModel(t *testing.T) {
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
		t.Skipf("load model: %v", err)
	}
	defer m.Close()
	if !m.SupportsImages() {
		t.Log("note: model reports no image support; tool test is text-only")
	}

	srv := openaisserver.New(m, "qwen4", 0)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body := `{
	  "model": "qwen4",
	  "messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}],
	  "tools": [{"type": "function", "function": {
	    "name": "get_weather",
	    "description": "Get the current weather in a city.",
	    "parameters": {"type": "object",
	      "properties": {"city": {"type": "string", "description": "City name"}},
	      "required": ["city"]}}}],
	  "max_tokens": 400,
	  "temperature": 0
	}`
	for attempt := 0; attempt < 2; attempt++ {
		resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatalf("post: %v", err)
		}
		var out struct {
			Choices []struct {
				Message struct {
					Content   string `json:"content"`
					ToolCalls []struct {
						Function struct {
							Name      string `json:"name"`
							Arguments string `json:"arguments"`
						} `json:"function"`
					} `json:"tool_calls"`
				} `json:"message"`
				FinishReason string `json:"finish_reason"`
			} `json:"choices"`
			Error string `json:"error"`
		}
		err = json.NewDecoder(resp.Body).Decode(&out)
		resp.Body.Close()
		if err != nil {
			t.Fatalf("decode: %v", err)
		}
		if out.Error != "" {
			t.Fatalf("server error: %s", out.Error)
		}
		if len(out.Choices) == 0 {
			t.Fatalf("no choices: %+v", out)
		}
		msg := out.Choices[0].Message
		t.Logf("finish=%q content=%q tool_calls=%d", out.Choices[0].FinishReason, msg.Content, len(msg.ToolCalls))
		for _, tc := range msg.ToolCalls {
			t.Logf("tool call: %s %s", tc.Function.Name, tc.Function.Arguments)
		}

		if len(msg.ToolCalls) == 0 {
			if attempt == 0 {
				t.Log("no tool call on the first attempt; retrying once (greedy decode is deterministic, so a repeat signals a real miss)")
			}
			continue
		}
		call := msg.ToolCalls[0]
		if call.Function.Name != "get_weather" {
			t.Fatalf("tool name = %q, want get_weather", call.Function.Name)
		}
		var args map[string]any
		if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
			t.Fatalf("arguments %q: %v", call.Function.Arguments, err)
		}
		city, _ := args["city"].(string)
		if !strings.Contains(strings.ToLower(city), "paris") {
			t.Fatalf("city = %q, want Paris", city)
		}
		return
	}
	t.Fatal("model produced no tool call")
}
