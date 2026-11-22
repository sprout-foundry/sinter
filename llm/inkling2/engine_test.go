//go:build cgo && darwin && arm64

package inkling2

import (
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestEngineLoad loads the checkpoint through the engine's public entry point,
// which is what an embedding application actually calls.
func TestEngineLoad(t *testing.T) {
	dir := modelDir(t)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	b, s := testBackend(t)
	defer s.Free()

	m, err := llm.NewModelWithBackend(dir, b)
	if err != nil {
		t.Fatalf("llm.NewModel: %v", err)
	}
	defer m.Close()

	if got := m.Config().Arch; got != "inkling2_loop_text" {
		t.Errorf("arch = %q, want inkling2_loop_text", got)
	}
}
