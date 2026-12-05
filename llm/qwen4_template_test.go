//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package llm

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// writeQwen4Tokenizer writes files shaped like the Qwen4 artifacts: a
// tokenizer.json with the family's markers and a chat_template.jinja with
// the effort line detection keys on.
func writeQwen4Tokenizer(t *testing.T, dir string) {
	t.Helper()
	tj := `{
	  "model": {"type": "BPE", "vocab": {"a": 10, "b": 11}, "merges": []},
	  "added_tokens": [
	    {"id": 1, "content": "<|im_start|>"},
	    {"id": 2, "content": "<|im_end|>"},
	    {"id": 3, "content": "<think>"},
	    {"id": 4, "content": "</think>"},
	    {"id": 5, "content": "<|vision_start|>"},
	    {"id": 6, "content": "<|image_pad|>"},
	    {"id": 7, "content": "<|vision_end|>"}
	  ]
	}`
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte(tj), 0o644); err != nil {
		t.Fatal(err)
	}
	// The reference template's markers. Qwen4's template also carries
	// preserve_thinking and <think>, so the effort line must win.
	jinja := `{{- '<|im_start|>system\n' + 'Reasoning effort is set to ' + effort + '.' -}}
{%- if preserve_thinking %}{{- '<think>' + reasoning + '</think>' }}{%- endif %}`
	if err := os.WriteFile(filepath.Join(dir, "chat_template.jinja"), []byte(jinja), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestQwen4ChatTemplateMatchesReference checks the Go Qwen4 template against
// the model's own chat_template.jinja rendered by transformers
// (testdata/qwen4_chat_template.json): effort line, history turns with kept
// reasoning, tool declarations and calls, tool results and both cues.
func TestQwen4ChatTemplateMatchesReference(t *testing.T) {
	dir := t.TempDir()
	writeQwen4Tokenizer(t, dir)
	tok, err := LoadTokenizer(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !tok.isQwen4() {
		t.Fatal("template not detected as Qwen4")
	}
	if tok.marksPreserveThinking {
		t.Fatal("Qwen4 template detected as the preserve-thinking family")
	}

	data, err := os.ReadFile("testdata/qwen4_chat_template.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Name     string           `json:"name"`
		Thinking bool             `json:"thinking"`
		Messages []fixtureMessage `json:"messages"`
		Tools    []fixtureTool    `json:"tools"`
		Want     string           `json:"want"`
	}
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			messages := fixtureMessages(c.Messages)
			tools := fixtureTools(c.Tools)
			// The engine's entry points: FormatChat (thinking on by
			// default), the explicit toggle, and the tools path.
			var got string
			if len(tools) > 0 {
				got = tok.formatQwen4Chat(messages, tools, c.Thinking)
			} else if c.Thinking {
				got = tok.FormatChat(messages)
			} else {
				got = tok.FormatChatThinking(messages, false)
			}
			if got != c.Want {
				t.Errorf("prompt mismatch:\n got %q\nwant %q", got, c.Want)
			}
		})
	}
}

// fixtureTool is a tool in the OpenAI wire form the reference template
// takes: the function's fields nested under "function".
type fixtureTool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
	} `json:"function"`
}

// fixtureTools flattens the wire form into the engine's ToolSpec.
func fixtureTools(in []fixtureTool) []ToolSpec {
	out := make([]ToolSpec, 0, len(in))
	for _, t := range in {
		out = append(out, ToolSpec{Type: t.Type, Name: t.Function.Name,
			Description: t.Function.Description, Parameters: t.Function.Parameters})
	}
	return out
}

// fixtureMessage is ChatMessage with JSON tags; the engine type has none.
type fixtureMessage struct {
	Role             string        `json:"role"`
	Content          string        `json:"content"`
	ReasoningContent string        `json:"reasoning_content"`
	Name             string        `json:"name"`
	ToolCalls        []fixtureCall `json:"tool_calls"`
	ToolCallID       string        `json:"tool_call_id"`
}

type fixtureCall struct {
	ID   string `json:"id"`
	Name string `json:"name"`
	Args string `json:"args"`
}

func fixtureMessages(in []fixtureMessage) []ChatMessage {
	out := make([]ChatMessage, 0, len(in))
	for _, m := range in {
		msg := ChatMessage{Role: m.Role, Content: m.Content, ReasoningContent: m.ReasoningContent,
			Name: m.Name, ToolCallID: m.ToolCallID}
		for _, tc := range m.ToolCalls {
			msg.ToolCalls = append(msg.ToolCalls, ToolCall{ID: tc.ID, Name: tc.Name, Args: tc.Args})
		}
		out = append(out, msg)
	}
	return out
}

// TestQwen4TemplateDetection checks the marker the family keys on: the
// effort line's wording, and that its absence leaves other families alone.
func TestQwen4TemplateDetection(t *testing.T) {
	cases := map[string]bool{
		"{{ '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' }}": true,
		"{{ 'Reasoning effort is set to high.' }}":                                     false,
		"{# Reasoning effort is set to by the system #}":                               false,
		"{%- if preserve_thinking %}{{ '<think>' }}{%- endif %}":                       false,
		"{{ message.content }}":                                                        false,
		"":                                                                             false,
	}
	for tpl, want := range cases {
		dir := t.TempDir()
		if tpl != "" {
			p := filepath.Join(dir, "chat_template.jinja")
			if err := os.WriteFile(p, []byte(tpl), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		if got := detectQwen4Template(filepath.Join(dir, "chat_template.jinja")); got != want {
			t.Errorf("detect(%q) = %v, want %v", tpl, got, want)
		}
	}
}

// TestQwen4ToolCallArgumentForms checks the XML call rendering for the
// argument shapes the reference accepts (a JSON object) and the one it
// refuses (anything else), which must not break the prompt.
func TestQwen4ToolCallArgumentForms(t *testing.T) {
	render := func(args string) string {
		var sb strings.Builder
		writeQwen4ToolCall(&sb, ToolCall{ID: "c1", Name: "f", Args: args})
		return sb.String()
	}
	want := "<tool_call>\n<function=f>\n<parameter=city>\nParis\n</parameter>\n" +
		"<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
	if got := render(`{"city": "Paris", "days": 3}`); got != want {
		t.Errorf("object args:\n got %q\nwant %q", got, want)
	}
	// Non-string values render as JSON; a non-object renders no parameters.
	if got, want := render(`{"q": {"a": [1, 2]}, "s": "x"}`),
		"<tool_call>\n<function=f>\n<parameter=q>\n{\"a\": [1, 2]}\n</parameter>\n"+
			"<parameter=s>\nx\n</parameter>\n</function>\n</tool_call>"; got != want {
		t.Errorf("nested args:\n got %q\nwant %q", got, want)
	}
	if got, want := render(`[1, 2]`), "<tool_call>\n<function=f>\n</function>\n</tool_call>"; got != want {
		t.Errorf("array args: got %q, want %q", got, want)
	}
	if got, want := render(`not json`), "<tool_call>\n<function=f>\n</function>\n</tool_call>"; got != want {
		t.Errorf("bad args: got %q, want %q", got, want)
	}
}

// TestQwen4ToolSpecJSON checks the declared-tool wire form against the
// reference: a function wrapper with keys in template order.
func TestQwen4ToolSpecJSON(t *testing.T) {
	got := qwen4ToolSpecJSON(ToolSpec{
		Type:        "function",
		Name:        "get_weather",
		Description: "Get weather: temp < 100 & report °C",
		Parameters:  json.RawMessage(`{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}`),
	})
	want := `{"type": "function", "function": {"name": "get_weather", "description": "Get weather: temp < 100 & report °C", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}`
	if got != want {
		t.Errorf("\n got %s\nwant %s", got, want)
	}
}

// TestQwen4PrefixWithToolsIsPrefixOfPrompt pins the property cache warming
// relies on: the prefix rendered for a conversation with tools is a leading
// substring of the full prompt for the same conversation, tools and
// thinking setting. Qwen4 declares tools inside its first system turn, so a
// prefix that omitted them would never match a tool-using prompt.
func TestQwen4PrefixWithToolsIsPrefixOfPrompt(t *testing.T) {
	dir := t.TempDir()
	writeQwen4Tokenizer(t, dir)
	tok, err := LoadTokenizer(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	tools := []ToolSpec{{Type: "function", Name: "get_weather", Description: "w",
		Parameters: json.RawMessage(`{"type": "object"}`)}}
	msgs := []ChatMessage{
		{Role: "system", Content: "You are terse."},
		{Role: "user", Content: "Weather in Paris?"},
		{Role: "assistant", Content: "", ToolCalls: []ToolCall{{ID: "c1", Name: "get_weather", Args: `{"city": "Paris"}`}}},
		{Role: "tool", Content: `{"temp": 18}`, ToolCallID: "c1"},
	}
	for _, thinking := range []bool{true, false} {
		full := tok.formatQwen4Chat(msgs, tools, thinking)
		prefix := tok.formatQwen4Prefix(msgs, tools, thinking)
		if !strings.HasPrefix(full, prefix) {
			t.Errorf("thinking=%v: prefix is not a prefix of the prompt\n prefix %q\n full   %q", thinking, prefix, full)
		}
		if !strings.Contains(prefix, "# Tools") {
			t.Errorf("thinking=%v: prefix omits the tool declarations", thinking)
		}
		if strings.Contains(prefix, "<|im_start|>assistant\n<think>") && strings.HasSuffix(prefix, "<think>") {
			t.Errorf("thinking=%v: prefix ends with the generation cue", thinking)
		}
	}
	// Without tools the prefix still matches the plain prompt.
	plain := tok.formatQwen4Chat(msgs, nil, true)
	if got := tok.formatQwen4Prefix(msgs, nil, true); !strings.HasPrefix(plain, got) {
		t.Errorf("tool-free prefix is not a prefix of the tool-free prompt")
	}
	// And a prefix with tools is NOT a prefix of a tool-free prompt: the
	// declarations change the first system turn.
	if strings.HasPrefix(tok.formatQwen4Chat(msgs, nil, true), tok.formatQwen4Prefix(msgs, tools, true)) {
		t.Errorf("a tool-declaring prefix matched a tool-free prompt")
	}
}
