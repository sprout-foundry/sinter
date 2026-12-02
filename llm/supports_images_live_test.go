//go:build darwin && arm64 && cgo

package llm_test

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestSupportsImagesMatchesEngine pins SupportsImages against real
// checkpoints: it must say true exactly for the architectures that run
// the vision path (lfm3_vl, qwen3_5 with a tower) and false for a
// checkpoint whose config carries a vision_config the engine has no
// implementation for (gemma4). A false positive here is a hard error
// mid-request for a user who attached an image.
func TestSupportsImagesMatchesEngine(t *testing.T) {
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	cases := []struct {
		dir  string
		want bool
	}{
		{"lfm3-vl-2b-5bit", true},
		{"qwen3.5-4b-4bit", true},
		{"gemma-4-e2b-it-5bit", false},
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.dir, func(t *testing.T) {
			dir := filepath.Join(home, ".sprout-local", "models", tc.dir)
			if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
				t.Skipf("checkpoint not present at %s", dir)
			}
			m, err := llm.NewModel(dir)
			if err != nil {
				t.Fatalf("NewModel: %v", err)
			}
			defer m.Close()
			if got := m.SupportsImages(); got != tc.want {
				t.Fatalf("%s (%s): SupportsImages = %v, want %v", tc.dir, m.Config().Arch, got, tc.want)
			}
			// The static table and the loaded model must agree on every
			// real checkpoint: a caller that answers before load (the
			// picker) and one that answers after (the request path) must
			// never contradict each other.
			if got := llm.ArchSupportsImages(m.Config().Arch); got != tc.want {
				t.Fatalf("%s (%s): ArchSupportsImages = %v, want %v", tc.dir, m.Config().Arch, got, tc.want)
			}
		})
	}
}
