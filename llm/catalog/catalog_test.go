package catalog

import (
	"os"
	"path/filepath"
	"testing"
)

const testGB = 1024 * 1024 * 1024

// TestSelectModelForRAM checks auto-selection picks the largest installed,
// fitting SUGGESTED model — never a risky stretch pick. Stretch models are
// only reachable via explicit user selection (SelectableForRAM), not
// automatic RAM-based resolution... except as graceful degradation: when
// NOTHING at or below the suggested tier is installed, the walk may use a
// fitting installed stretch model rather than fail outright.
func TestSelectModelForRAM(t *testing.T) {
	root := t.TempDir()
	for _, d := range []string{"minicpm5-2b-mlx", "gemma-4-e2b-it-5bit", "qwen3.5-4b-4bit", "qwen3.5-9b-4bit"} {
		if err := os.MkdirAll(filepath.Join(root, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}

	cases := []struct {
		name string
		ram  uint64
		want string // expected Dir basename, or "" for error
	}{
		{"1gb", 1 * testGB, "minicpm5-2b-mlx"},
		{"4gb", 4 * testGB, "minicpm5-2b-mlx"},
		// 8GB: qwen3.5-4b is only a STRETCH pick here (MinRAMSelect=8GB,
		// MinRAMSuggested=16GB) — auto-selection must not pick it. The
		// suggested default is minicpm5-2b (SOTA 2B class).
		{"8gb", 8 * testGB, "minicpm5-2b-mlx"},
		{"16gb", 16 * testGB, "qwen3.5-4b-4bit"},
		{"24gb", 24 * testGB, "qwen3.5-9b-4bit"},
		{"32gb", 32 * testGB, "qwen3.5-9b-4bit"}, // 35b-a3b never auto-selected
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m, err := SelectModelForRAM(root, tc.ram)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if filepath.Base(m.Dir) != tc.want {
				t.Fatalf("got %s, want %s", filepath.Base(m.Dir), tc.want)
			}
		})
	}
}

// TestSelectModelForRAMStretchOnlyInstalled guards the graceful-degradation
// path: a machine with ONLY a stretch-tier model installed still gets it
// picked (over an outright error), and — since the minicpm5-2b catalog
// addition — the walk must reach stretch tiers beyond suggestedIdx+1: at
// 8GB with only a qwen3.5-4b tuned variant installed, the +1 slot belongs
// to minicpm5-2b (not installed), and the old two-step walk gave up even
// though a fitting model was present.
func TestSelectModelForRAMStretchOnlyInstalled(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "qwen3.5-4b-sprout-tuned-mlx-q5")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}

	m, err := SelectModelForRAM(root, 8*testGB)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if filepath.Base(m.Dir) != "qwen3.5-4b-sprout-tuned-mlx-q5" {
		t.Fatalf("got %s, want the installed tuned 4b variant", filepath.Base(m.Dir))
	}
}

// TestCatalogThresholdsMonotonic ensures each catalog entry's MinRAMSelect
// and MinRAMSuggested are both >= the previous entry's, when sorted by
// MinRAMSuggested — the tier walk in TieredCatalogForRAM depends on this.
func TestCatalogThresholdsMonotonic(t *testing.T) {
	sorted := sortedCatalog()
	prev := -1
	for i, m := range sorted {
		// Explicit-only entries sort by their MaxUint64 "never suggested"
		// marker, not by a real RAM tier, and selection skips them — their
		// MinRAMSelect tracks the model's own size, not the tier order.
		if m.ExplicitOnly {
			continue
		}
		if prev >= 0 && m.MinRAMSelect < sorted[prev].MinRAMSelect {
			t.Fatalf("MinRAMSelect not monotonic: %s (%d) after %s (%d)",
				m.Name, m.MinRAMSelect, sorted[prev].Name, sorted[prev].MinRAMSelect)
		}
		prev = i
	}
}

// TestMiniCPM5InCatalog pins MiniCPM5-2B's catalog placement: a 2B 4-bit
// model fits anywhere (MinRAM 0 like gemma4-e2b), and the "largest fitting
// suggested" rule must not let it shadow larger models on big machines —
// with equal MinRAMSuggested (0), sortedCatalog keeps input order, and
// minicpm5-2b is listed FIRST, so it is the suggested default for small
// machines (SOTA for its size class; the right pick for 8GB) while
// qwen3.5-4b takes over from 16GB.
func TestMiniCPM5InCatalog(t *testing.T) {
	if m := RecommendModelForRAM(4 * testGB); m.Name != "minicpm5-2b" {
		t.Fatalf("small-RAM suggestion = %s, want minicpm5-2b (SOTA 2B default)", m.Name)
	}
	if m := RecommendModelForRAM(8 * testGB); m.Name != "minicpm5-2b" {
		t.Fatalf("8GB suggestion = %s, want minicpm5-2b", m.Name)
	}
	// minicpm5-2b is known and selectable everywhere, including 1GB machines
	// (as the suggested default, with gemma4-e2b as an eligible alternative).
	status, known := SelectableForRAM("minicpm5-2b", 1*testGB)
	if !known || status != TierSuggested {
		t.Fatalf("minicpm5-2b at 1GB: known=%v status=%v, want known + suggested", known, status)
	}
	// At 128GB it must never be the suggested default (bigger models win).
	if m := RecommendModelForRAM(128 * testGB); m.Name == "minicpm5-2b" {
		t.Fatal("minicpm5-2b should not be the suggested default on a 128GB machine")
	}
}

// TestLFM3VLInCatalog pins LFM3-VL-2B's placement: a ~1.6GB vision model
// that fits anywhere (MinRAMSelect 0) but is explicit-only, so it must be
// selectable with a warning on small machines and never be the suggestion.
func TestLFM3VLInCatalog(t *testing.T) {
	for _, ram := range []uint64{4, 8, 64} {
		status, known := SelectableForRAM("lfm3-vl-2b", ram*testGB)
		if !known || status != TierStretch {
			t.Fatalf("lfm3-vl-2b at %dGB: known=%v status=%v, want known + stretch", ram, known, status)
		}
		if m := RecommendModelForRAM(ram * testGB); m.Name == "lfm3-vl-2b" {
			t.Fatalf("lfm3-vl-2b must never be the suggested default (was at %dGB)", ram)
		}
	}
}

// TestRecommendModelForRAM checks the pure-RAM recommendation (the safe
// "suggested" tier only).
func TestRecommendModelForRAM(t *testing.T) {
	cases := []struct {
		ram  uint64
		want string
	}{
		{1 * testGB, "minicpm5-2b"},
		{4 * testGB, "minicpm5-2b"},
		{8 * testGB, "minicpm5-2b"},
		{16 * testGB, "qwen3.5-4b"},
		{24 * testGB, "qwen3.5-9b"},
		{32 * testGB, "qwen3.5-9b"},
		{40 * testGB, "qwen3.5-9b"},
		{48 * testGB, "qwen3.6-35b-a3b"},  // the MoE is the default from 48GB
		{128 * testGB, "qwen3.6-35b-a3b"}, // qwen3.8-27b is explicit only
	}
	for _, tc := range cases {
		m := RecommendModelForRAM(tc.ram)
		if m.Name != tc.want {
			t.Fatalf("RecommendModelForRAM(%dGB) = %s, want %s", tc.ram/testGB, m.Name, tc.want)
		}
	}
}

// TestTieredCatalogForRAM locks in the exact suggested/eligible/stretch/
// blocked matrix requested: <8GB suggested=gemma4-e2b no stretch; 8-16GB
// suggested=gemma4-e2b stretch=qwen3.5-4b; 16-24GB suggested=qwen3.5-4b
// (gemma4-e2b now a safe downgrade, not blocked) stretch=qwen3.5-9b;
// 24-32GB suggested=qwen3.5-9b no stretch; 32-48GB suggested=qwen3.5-9b
// stretch=qwen3.6-35b-a3b and qwen3.8-27b; 48GB+ suggested=qwen3.6-35b-a3b
// stretch=qwen3.8-27b (explicit only, so it is never suggested).
// Anything smaller than suggested is always a selectable (eligible)
// downgrade, never blocked — only tiers beyond the one-up stretch are
// genuinely blocked.
func TestTieredCatalogForRAM(t *testing.T) {
	cases := []struct {
		name   string
		ram    uint64
		expect map[string]TierStatus
	}{
		{"4gb", 4 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierSuggested, "gemma4-e2b": TierStretch, "qwen3.5-4b": TierBlocked, "qwen3.5-9b": TierBlocked, "qwen3.6-35b-a3b": TierBlocked,
		}},
		{"8gb", 8 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierSuggested, "gemma4-e2b": TierStretch, "qwen3.5-4b": TierStretch, "qwen3.5-9b": TierBlocked, "qwen3.6-35b-a3b": TierBlocked,
		}},
		{"12gb", 12 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierSuggested, "gemma4-e2b": TierStretch, "qwen3.5-4b": TierStretch, "qwen3.5-9b": TierBlocked, "qwen3.6-35b-a3b": TierBlocked,
		}},
		{"16gb", 16 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "qwen3.5-4b": TierSuggested, "qwen3.5-9b": TierStretch, "qwen3.6-35b-a3b": TierBlocked,
		}},
		{"20gb", 20 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "qwen3.5-4b": TierSuggested, "qwen3.5-9b": TierStretch, "qwen3.6-35b-a3b": TierBlocked,
		}},
		{"24gb", 24 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "qwen3.5-4b": TierEligible, "qwen3.5-9b": TierSuggested, "qwen3.6-35b-a3b": TierBlocked,
		}},
		{"28gb", 28 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "qwen3.5-4b": TierEligible, "qwen3.5-9b": TierSuggested, "qwen3.6-35b-a3b": TierBlocked,
		}},
		{"32gb", 32 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "qwen3.5-4b": TierEligible, "qwen3.5-9b": TierSuggested, "qwen3.8-27b": TierStretch, "qwen3.6-35b-a3b": TierStretch,
		}},
		{"48gb", 48 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "qwen3.5-4b": TierEligible, "qwen3.5-9b": TierEligible, "qwen3.8-27b": TierStretch, "qwen3.6-35b-a3b": TierSuggested,
		}},
		{"128gb", 128 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "qwen3.5-4b": TierEligible, "qwen3.5-9b": TierEligible, "qwen3.8-27b": TierStretch, "qwen3.6-35b-a3b": TierSuggested,
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			tiered := TieredCatalogForRAM(tc.ram)
			got := map[string]TierStatus{}
			for _, tm := range tiered {
				got[tm.Model.Name] = tm.Status
			}
			for name, want := range tc.expect {
				if got[name] != want {
					t.Errorf("%s at %s: got %v, want %v", name, tc.name, got[name], want)
				}
			}
		})
	}
}

// TestSelectableForRAM exercises the direct per-model gate check used by
// /model selection.
func TestSelectableForRAM(t *testing.T) {
	// On an 8GB machine: 4b is a warned stretch, 9b is blocked outright.
	status, known := SelectableForRAM("qwen3.5-4b", 8*testGB)
	if !known || status != TierStretch {
		t.Fatalf("qwen3.5-4b at 8GB: got known=%v status=%v, want known=true status=stretch", known, status)
	}
	status, known = SelectableForRAM("qwen3.5-9b", 8*testGB)
	if !known || status != TierBlocked {
		t.Fatalf("qwen3.5-9b at 8GB: got known=%v status=%v, want known=true status=blocked", known, status)
	}
	if _, known := SelectableForRAM("not-a-real-model", 128*testGB); known {
		t.Fatal("expected unknown model name to report known=false")
	}
}

// TestSelectModelForRAMNeverPicksExplicitOnly: an explicit-only model is
// never loaded unasked, not even when it is the only model installed.
func TestSelectModelForRAMNeverPicksExplicitOnly(t *testing.T) {
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "qwen3.8-27b-4bit"), 0o755); err != nil {
		t.Fatal(err)
	}
	if m, err := SelectModelForRAM(root, 64*testGB); err == nil {
		t.Fatalf("picked %s; an explicit-only model must not load unasked", m.Name)
	}
	if err := os.MkdirAll(filepath.Join(root, "qwen3.5-9b-4bit"), 0o755); err != nil {
		t.Fatal(err)
	}
	m, err := SelectModelForRAM(root, 64*testGB)
	if err != nil || m.Name != "qwen3.5-9b" {
		t.Fatalf("got %v, %v; want qwen3.5-9b", m, err)
	}
	if status, ok := SelectableForRAM("qwen3.8-27b", 64*testGB); !ok || status != TierStretch {
		t.Fatalf("qwen3.8-27b at 64GB: %v %v; it stays selectable by name", status, ok)
	}
}

// TestSelectModelForRAMPrefersTheMoE: from 48GB the installed MoE is the
// pick over a smaller dense model, and the explicit-only 27B never is.
func TestSelectModelForRAMPrefersTheMoE(t *testing.T) {
	root := t.TempDir()
	for _, d := range []string{"qwen3.5-9b-4bit", "qwen3.6-35b-a3b-4bit", "qwen3.8-27b-4bit"} {
		if err := os.MkdirAll(filepath.Join(root, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	for _, tc := range []struct {
		ram  uint64
		want string
	}{{32 * testGB, "qwen3.5-9b"}, {48 * testGB, "qwen3.6-35b-a3b"}, {64 * testGB, "qwen3.6-35b-a3b"}} {
		m, err := SelectModelForRAM(root, tc.ram)
		if err != nil || m.Name != tc.want {
			t.Errorf("%dGB: got %v, %v; want %s", tc.ram/testGB, m, err, tc.want)
		}
	}
}
