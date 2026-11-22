//go:build cgo && darwin && arm64

package inkling2

import (
	"runtime"
	"testing"

	_ "github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

func testBackend(t *testing.T) (tensor.Backend, tensor.Stream) {
	t.Helper()
	for _, b := range tensor.RegisteredBackends() {
		if b.Available() {
			s, err := b.DefaultGPUStream()
			if err != nil {
				t.Fatalf("stream: %v", err)
			}
			return b, s
		}
	}
	t.Skip("no GPU backend available")
	return nil, nil
}

func TestLoadWeights(t *testing.T) {
	dir := modelDir(t)

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	b, s := testBackend(t)
	defer s.Free()

	m, err := Load(dir, b, s)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.FreeWeights()

	if m.w == nil {
		t.Fatal("weights nil")
	}
	if len(m.w.layers) != 24 {
		t.Fatalf("layers = %d, want 24", len(m.w.layers))
	}

	// Spot-check the loop layers got their message gates.
	for i := m.cfg.CoreStart; i < m.cfg.CoreEnd; i++ {
		lw := m.w.layers[i]
		if lw.qMessageGate == nil || lw.kMessageGate == nil ||
			lw.vMessageGate == nil || lw.mlpMessageGate == nil {
			t.Errorf("layer %d (loop) missing message gates", i)
		}
	}
	// Layer 0 has no attention_input.
	if m.w.layers[0].attentionInputQuery != nil {
		t.Error("layer 0 should have no attention_input")
	}
	// Layer 1 is a local layer inside the first block: one query.
	if q := m.w.layers[1].attentionInputQuery; q == nil {
		t.Error("layer 1 missing attention_input")
	} else if got := q.Shape(); got[0] != 1 && len(got) != 1 {
		t.Errorf("layer 1 attention_input shape = %v, want [hidden]", got)
	}
	// Layer 5 is full attention: three queries.
	if q := m.w.layers[5].attentionInputQuery; q == nil {
		t.Error("layer 5 missing attention_input")
	} else if got := q.Shape(); len(got) != 2 || got[0] != 3 {
		t.Errorf("layer 5 attention_input shape = %v, want [3, hidden]", got)
	}

	// Expert quantization should be detected as 4-bit with group 16.
	e := m.w.layers[0].mlp.gateUp
	if e.bits != 4 || e.groupSize != 16 {
		t.Errorf("expert quant = %d-bit group %d, want 4-bit group 16", e.bits, e.groupSize)
	}
	if e.mode != "nvfp4" {
		t.Errorf("expert mode = %q, want nvfp4", e.mode)
	}
}
