package llm

import (
	"math"
	"os"
	"strings"
	"testing"
)

// TestMoESortedPrefillParityLiveModel checks that prefilling with the routed
// (token, expert) pairs sorted by expert gives the same last-position logits
// as the unsorted gather, up to accumulation-order noise: the sorted
// gather_qmm runs a different kernel, so the bits differ but the
// distribution must stay within the noise of an equally valid choice like
// the prefill chunk size. Skips when SINTER_MOE_MODEL (an MoE checkpoint such
// as qwen3.6-35b-a3b-4bit) isn't set.
func TestMoESortedPrefillParityLiveModel(t *testing.T) {
	t.Setenv("SINTER_PREFIX_DISK", "0")
	dir := os.Getenv("SINTER_MOE_MODEL")
	if dir == "" {
		t.Skip("SINTER_MOE_MODEL not set")
	}
	m, err := NewModel(dir)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	defer m.Close()
	var code strings.Builder
	for i := 0; i < 40; i++ {
		code.WriteString("func Add" + string(rune('A'+i%26)) + "(a, b int) int { return a + b }\n")
	}
	ids := m.tokenizer.Encode(m.FormatChatForModel([]ChatMessage{
		{Role: "system", Content: "You review Go code."},
		{Role: "user", Content: code.String() + "\nWhich of these functions differ from each other? Answer briefly."},
	}))

	prefill := func() []float32 {
		var logits []float32
		var perr error
		m.runOnGPUThread(func() {
			s, err := m.backend.DefaultGPUStream()
			if err != nil {
				perr = err
				return
			}
			m.stream = s
			m.arch.SetStream(s)
			cache := NewKVCache(m.cacheSlots(), s, m.backend)
			defer cache.Free()
			logits, perr = m.prefillText(ids, 0, cache)
		})
		if perr != nil {
			t.Fatalf("prefill: %v", perr)
		}
		return logits
	}
	sorted := prefill()
	t.Setenv("SINTER_MOE_SORT", "0")
	unsorted := prefill()

	// The noise floor: the same unsorted prefill, chunked differently.
	t.Setenv("SINTER_PREFILL_CHUNK", "256")
	rechunked := prefill()

	floorCos, floorDiff := logitAgreement(unsorted, rechunked)
	cos, maxDiff := logitAgreement(sorted, unsorted)
	t.Logf("%d prompt tokens: sorted vs unsorted cosine=%.6f maxAbsDiff=%.4f; rechunk floor cosine=%.6f maxAbsDiff=%.4f",
		len(ids), cos, maxDiff, floorCos, floorDiff)
	if argmax(sorted) != argmax(unsorted) || cos < floorCos-0.005 {
		t.Fatalf("sorted MoE prefill logits diverged beyond the rechunk noise floor: cosine=%.6f (floor %.6f), argmax %d vs %d",
			cos, floorCos, argmax(sorted), argmax(unsorted))
	}
}

func logitAgreement(x, y []float32) (cosine, maxAbsDiff float64) {
	var dot, nx, ny float64
	for i := range x {
		a, b := float64(x[i]), float64(y[i])
		dot += a * b
		nx += a * a
		ny += b * b
		maxAbsDiff = math.Max(maxAbsDiff, math.Abs(a-b))
	}
	return dot / math.Sqrt(nx*ny), maxAbsDiff
}
