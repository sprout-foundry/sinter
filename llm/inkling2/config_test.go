//go:build cgo && darwin && arm64

package inkling2

import (
	"os"
	"path/filepath"
	"testing"
)

func modelDir(t *testing.T) string {
	t.Helper()
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	dir := filepath.Join(home, ".sprout-local", "models", "inkling-2-mini-4bit")
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		t.Skipf("checkpoint not present at %s", dir)
	}
	return dir
}

func TestLoadConfig(t *testing.T) {
	dir := modelDir(t)
	cfg, err := LoadConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.HiddenSize != 2304 {
		t.Errorf("hidden size = %d, want 2304", cfg.HiddenSize)
	}
	if cfg.NumHiddenLayers != 24 {
		t.Errorf("layers = %d, want 24", cfg.NumHiddenLayers)
	}
	if cfg.CoreStart != 6 || cfg.CoreEnd != 18 || cfg.NumPasses != 3 {
		t.Errorf("loop = [%d,%d) x%d, want [6,18) x3", cfg.CoreStart, cfg.CoreEnd, cfg.NumPasses)
	}
	if cfg.NRoutedExperts != 128 || cfg.NumExpertsPerTok != 8 {
		t.Errorf("moe = %d experts top-%d, want 128 top-8", cfg.NRoutedExperts, cfg.NumExpertsPerTok)
	}
	if got := len(cfg.LocalLayer); got != 24 {
		t.Errorf("local layer flags = %d, want 24", got)
	}
	if cfg.LocalLayer[5] {
		t.Error("layer 5 should be full attention")
	}
	if !cfg.LocalLayer[0] {
		t.Error("layer 0 should be sliding window")
	}

	// 24 physical layers, 3 passes over 12 core layers: 24 + 2*12 = 48 visits.
	visits := (cfg.CoreStart) + cfg.NumPasses*(cfg.CoreEnd-cfg.CoreStart) + (cfg.NumHiddenLayers - cfg.CoreEnd)
	if visits != 48 {
		t.Errorf("layer visits = %d, want 48", visits)
	}
}
