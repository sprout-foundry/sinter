//go:build darwin && arm64 && cgo

package llm_test

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestSupportsImagesMatchesEngine pins SupportsImages against real
// checkpoints. The loaded model must say true exactly when it can run an
// image: the architecture has a vision path and this checkpoint loaded a
// tower. A false positive is a hard error mid-request for a user who
// attached an image, which is what a text-only export of a multimodal
// model produced before the tower check — it keeps the vision code path
// and even the vision_config block, but ships no weights to run.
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
		// Marks images with <|unused_200054|> rather than <|image_pad|>;
		// the tower alone is not enough, the marker must resolve too.
		{"inkling-2-mini-4bit", true},
		// Same architecture as the two above-ground cases, with the tower
		// quantized into the checkpoint instead of left in bf16.
		{"qwen3.5-4b-sprout-tuned-mlx-q5", true},
		// Qwen4: the tower is bf16 in a 4-bit checkpoint, and the
		// architecture gates on the tower key under either weight layout.
		{"qwen4-35b-a3b-4bit", true},
		// Text-only export of a multimodal architecture: vision_config is
		// still in config.json, the tower weights are not.
		{"qwen3.5-9b-sprout-tuned-mlx-q5", false},
		// A vision_config the engine has no implementation for.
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
			// The static table answers "could this architecture take images"
			// before any weights load; it is necessary, never sufficient.
			// A model that takes images must have an architecture listed,
			// so a disagreement here means the table is missing an entry.
			if tc.want && !llm.ArchSupportsImages(m.Config().Arch) {
				t.Fatalf("%s (%s): SupportsImages is true but ArchSupportsImages is false", tc.dir, m.Config().Arch)
			}
		})
	}
}
