// Command remoteverify exercises sinter's remote (llama.cpp) backend
// end-to-end against a live server, proving NewModel delegates and the
// onToken(tokenID) streaming contract holds. Not part of the package build.
//
//	go run -tags ggml ./cmd/remoteverify
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"strings"
	"time"

	"github.com/sprout-foundry/sinter/llm"
)

func main() {
	log.SetFlags(0)

	// NewModel is the entry point sprout-local uses. With a reachable server
	// (or SINTER_LLM_URL set) it returns a remote-backed Model.
	m, err := llm.NewModel("")
	if err != nil {
		fmt.Fprintf(os.Stderr, "NewModel: %v\n", err)
		os.Exit(1)
	}
	defer m.Close()

	fmt.Printf("Config.Arch = %q\n", m.Config().Arch)
	fmt.Printf("ContextLength = %d\n", m.ContextLength())

	rendered := m.FormatChat([]llm.ChatMessage{
		{Role: "system", Content: "You are a terse assistant."},
		{Role: "user", Content: "Reply with exactly the word: PONG"},
	})
	fmt.Printf("FormatChat rendered %d chars\n", len(rendered))

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	var nTokens int
	var text strings.Builder
	start := time.Now()
	err = m.Generate(ctx, rendered, llm.GenerateConfig{
		MaxTokens:         24,
		Temperature:       0,
		TopP:              0.95,
		TopK:              20,
		RepetitionPenalty: 1.0,
	}, func(id int) {
		nTokens++
		text.WriteString(m.DecodeToken(id))
	})
	elapsed := time.Since(start)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Generate: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("Generate: %d tokens in %v (%.1f tok/s): %q\n",
		nTokens, elapsed.Round(time.Millisecond), float64(nTokens)/elapsed.Seconds(), strings.TrimSpace(text.String()))

	ids := m.TokenizerEncode("hello world")
	fmt.Printf("TokenizerEncode(\"hello world\") = %v\n", ids)
	fmt.Printf("LastPromptMs = %d\n", m.LastPromptMs())

	if nTokens == 0 {
		fmt.Fprintln(os.Stderr, "FAIL: no tokens generated")
		os.Exit(1)
	}
	fmt.Println("OK: remote backend works end-to-end")
}
