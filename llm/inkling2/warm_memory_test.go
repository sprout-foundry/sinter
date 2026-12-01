//go:build cgo && darwin && arm64

package inkling2

import (
	"context"
	"runtime"
	"strings"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/mlx"
)

// TestWarmPrefixMemoryPeak reproduces sprout's startup sequence on a
// system-prompt-sized prefix: WarmSystemPrefix, then a first turn that
// extends the warmed slot. Both must stay near the weights in memory. The
// ceiling is loose on purpose: it catches the two regressions that each cost
// ~20 GB (an unchunked or never-evaluated prefill, and a warm slot the first
// turn cannot reuse, which re-prefills the whole prompt) without tracking
// driver-level noise.
func TestWarmPrefixMemoryPeak(t *testing.T) {
	dir := modelDir(t)
	t.Setenv("SINTER_PREFIX_DISK", "0")
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	m, err := llm.NewModel(dir)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	defer m.Close()

	var sb strings.Builder
	for sb.Len() < 11000 {
		sb.WriteString("func helper() error { if err := doThing(); err != nil { return err }; return nil }\n\n")
	}
	sys := sb.String()
	sysPrompt := m.FormatChat([]llm.ChatMessage{{Role: "system", Content: sys}})
	conv := m.FormatChat([]llm.ChatMessage{{Role: "system", Content: sys}, {Role: "user", Content: "Summarize the file in one sentence."}})

	if err := mlx.ResetPeakMemory(); err != nil {
		t.Skipf("ResetPeakMemory: %v", err)
	}
	if err := m.WarmSystemPrefix(sysPrompt); err != nil {
		t.Fatalf("WarmSystemPrefix: %v", err)
	}
	afterWarm, err := mlx.PeakMemory()
	if err != nil {
		t.Fatalf("PeakMemory: %v", err)
	}
	cfg := llm.GenerateConfig{MaxTokens: 8, Temperature: 0}
	if err := m.Generate(context.Background(), conv, cfg, nil); err != nil {
		t.Fatalf("Generate: %v", err)
	}
	afterTurn, err := mlx.PeakMemory()
	if err != nil {
		t.Fatalf("PeakMemory: %v", err)
	}

	const ceiling = 28 << 30
	gb := func(b uint64) float64 { return float64(b) / (1 << 30) }
	if afterWarm > ceiling || afterTurn > ceiling {
		t.Fatalf("peak memory: warm=%.1f GB, first turn=%.1f GB; want <= %.0f GB (weights are ~16.5 GB)", gb(afterWarm), gb(afterTurn), gb(ceiling))
	}
	t.Logf("peak memory: warm=%.1f GB, first turn=%.1f GB", gb(afterWarm), gb(afterTurn))
}
