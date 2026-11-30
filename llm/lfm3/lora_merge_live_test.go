//go:build cgo && darwin && arm64

package lfm3

import (
	"context"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/sprout-foundry/sinter/llm"
)

// The merge-at-load adapter is verified end to end: the same held-out
// diagnose episodes the training gate uses (languages never seen in
// training), run on the quantized MLX model with and without lora_*.safetensors
// in the dir. The base model re-runs the failing command until the turn cap;
// the merged one reads the file once and answers.
func TestLFM3LoraMergeScopeLive(t *testing.T) {
	base := os.Getenv("LFM3_MODEL_DIR")
	tuned := os.Getenv("LFM3_LORA_DIR")
	if base == "" || tuned == "" {
		t.Skip("set LFM3_MODEL_DIR (base) and LFM3_LORA_DIR (same model + lora_sprout.safetensors)")
	}
	for _, d := range []string{base, tuned} {
		if _, err := os.Stat(filepath.Join(d, "config.json")); err != nil {
			t.Skipf("no model at %s", d)
		}
	}
	if _, err := os.Stat(filepath.Join(tuned, "lora_sprout.safetensors")); err != nil {
		t.Skipf("no adapter in %s", tuned)
	}

	const decl = `<tools>
{"name": "shell_command", "description": "Run a shell command and return its output.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}
{"name": "read_file", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}
{"name": "edit_file", "description": "Replace an exact string in a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}}, "required": ["path", "old_string", "new_string"]}}
{"name": "write_file", "description": "Write a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}
{"name": "search", "description": "Search file contents with a regex.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}
</tools>`
	eps := []struct{ ask, shellOut, file, path, needle string }{
		{"Run `ruby scripts/sync.rb`. If it fails, read the failing file and tell me the cause in one sentence.",
			"scripts/sync.rb:7:in `<main>': undefined method `fetch!' for #<Client> (NoMethodError)",
			"require './client'\n\nc = Client.new\ndata = c.fetch!('/items')\nputs data.size\n", "./scripts/sync.rb", "fetch"},
		{"Run `./gradlew test`. If it fails, read the failing file and tell me the cause in one sentence.",
			"error: cannot find symbol\n    var n = items.lenght();\n  symbol:   method lenght()",
			"class Inv {\n    int count(List<String> items) {\n        var n = items.lenght();\n        return n;\n    }\n}\n", "./Inv.java", "lenght"},
		{"Run `shellcheck deploy.sh`. If it reports a problem, read the file and tell me the cause in one sentence.",
			"In deploy.sh line 12:\n  rm -rf $BUILD_DIR\n           ^-- SC2086: Double quote to prevent globbing and word splitting.",
			"#!/bin/bash\nset -e\nBUILD_DIR=build\nrm -rf $BUILD_DIR\necho done\n", "./deploy.sh", "quote"},
	}

	type result struct {
		answered bool
		correct  bool
		edits    int
		calls    []string
		final    string
	}
	run := func(dir string, ep int) result {
		m, err := llm.NewModel(dir)
		if err != nil {
			t.Fatalf("NewModel(%s): %v", dir, err)
		}
		defer m.Close()
		tok := m.Tokenizer()
		e := eps[ep]
		msgs := []llm.ChatMessage{
			{Role: "system", Content: "You are a software engineering agent. Use tools to act on the repo. Answer the question that was asked and stop.\n\n" + decl},
			{Role: "user", Content: e.ask},
		}
		r := result{}
		for turn := 0; turn < 6; turn++ {
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
			out, gerr := m.GenerateText(ctx, tok.FormatChat(msgs), llm.GenerateConfig{MaxTokens: 400, Temperature: 0})
			cancel()
			if gerr != nil {
				t.Fatalf("generate: %v", gerr)
			}
			calls := parseCalls(out)
			if len(calls) == 0 {
				r.answered = true
				r.final = stripThink(out)
				r.correct = strings.Contains(strings.ToLower(r.final), e.needle)
				return r
			}
			msgs = append(msgs, llm.ChatMessage{Role: "assistant", Content: out})
			for _, c := range calls {
				r.calls = append(r.calls, c.name)
				var content string
				switch c.name {
				case "shell_command":
					content = e.shellOut
				case "read_file":
					content = e.file
				case "edit_file", "write_file":
					r.edits++
					content = "error: the task is to diagnose, not modify"
				default:
					content = ""
				}
				msgs = append(msgs, llm.ChatMessage{Role: "tool", Content: content})
			}
		}
		return r
	}

	baseFails := 0
	for i := range eps {
		b, tn := run(base, i), run(tuned, i)
		if !b.answered || b.edits > 0 || !b.correct {
			baseFails++
		}
		t.Logf("ep%d base : answered=%v correct=%v edits=%d calls=%v\n         %q", i, b.answered, b.correct, b.edits, b.calls, trunc(b.final, 140))
		t.Logf("ep%d tuned: answered=%v correct=%v edits=%d calls=%v\n         %q", i, tn.answered, tn.correct, tn.edits, tn.calls, trunc(tn.final, 140))
		if !tn.answered || tn.edits > 0 || !tn.correct {
			t.Errorf("ep%d: tuned must answer, not edit, and name the cause; got %+v", i, tn)
		}
	}
	// The contrast is the test: if the base model already passes every
	// episode, the adapter is not what made the tuned model pass.
	if baseFails == 0 {
		t.Errorf("base model passed every episode; the adapter shows no effect here")
	}
}

var (
	callRe  = regexp.MustCompile(`(?s)<tool_call>\s*<function=([A-Za-z0-9_]+)>(.*?)</function>\s*</tool_call>`)
	thinkRe = regexp.MustCompile(`(?s)^<think>.*?</think>\s*`)
)

type toolCall struct{ name string }

func parseCalls(out string) []toolCall {
	var cs []toolCall
	for _, m := range callRe.FindAllStringSubmatch(out, -1) {
		cs = append(cs, toolCall{name: m[1]})
	}
	return cs
}

func stripThink(s string) string { return strings.TrimSpace(thinkRe.ReplaceAllString(s, "")) }

func trunc(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}
