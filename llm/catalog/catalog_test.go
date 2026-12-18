package catalog

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const testGB = 1024 * 1024 * 1024

// TestMain makes the selection tests hermetic against a live llama.cpp
// server. SelectModelForRAM's remote-inference branch asks the server what
// it is serving (llm.RemoteServedModel) before falling back to the
// installed-model scan these tests install into a temp dir. On a machine
// with a server running on the default port, that query would return the
// served model and short-circuit the scan. Pointing SINTER_LLM_URL at a
// dead port makes RemoteServedModel return "" (no server there) while
// RemoteInferenceActive stays true (it still probes the default port), so
// the tests exercise the remote branch + installed-scan fallthrough
// deterministically regardless of machine state.
func TestMain(m *testing.M) {
	os.Setenv("SINTER_LLM_URL", "http://127.0.0.1:1")
	os.Exit(m.Run())
}

// TestSelectModelForRAM checks auto-selection picks the largest installed,
// fitting SUGGESTED model — never a risky stretch pick. Stretch models are
// only reachable via explicit user selection (SelectableForRAM), not
// automatic RAM-based resolution... except as graceful degradation: when
// NOTHING at or below the suggested tier is installed, the walk may use a
// fitting installed stretch model rather than fail outright.
func TestSelectModelForRAM(t *testing.T) {
	root := t.TempDir()
	for _, d := range []string{"minicpm5-2b-mlx", "gemma-4-e2b-it-5bit", "lfm3-vl-2b-5bit", "qwen3.5-4b-sprout-tuned-mlx-q5", "qwen3.5-9b-4bit"} {
		if err := os.MkdirAll(filepath.Join(root, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}

	cases := []struct {
		name string
		ram  uint64
		want string // expected Dir basename, or "" for error
	}{
		{"1gb", 1 * testGB, "lfm3-vl-2b-5bit"},
		{"4gb", 4 * testGB, "lfm3-vl-2b-5bit"},
		// 8GB: qwen3.5-4b is only a STRETCH pick here (MinRAMSelect=8GB,
		// MinRAMSuggested=1) — auto-selection must not pick it. The
		// suggested default is lfm3-vl-2b.
		{"8gb", 8 * testGB, "lfm3-vl-2b-5bit"},
		{"16gb", 16 * testGB, "lfm3-vl-2b-5bit"},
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
// model that fits anywhere (MinRAM 0 like gemma4-e2b) and is always an
// eligible alternative, but is never the suggested default — LFM3-VL-2B
// takes every tier below 24GB, and larger models win above that.
func TestMiniCPM5InCatalog(t *testing.T) {
	for _, ram := range []uint64{4, 8} {
		if m := RecommendModelForRAM(ram * testGB); m.Name == "minicpm5-2b" {
			t.Fatalf("minicpm5-2b should not be the suggested default at %dGB (LFM3 is)", ram)
		}
	}
	// minicpm5-2b is known and selectable everywhere, including 1GB machines.
	status, known := SelectableForRAM("minicpm5-2b", 1*testGB)
	if !known || status != TierEligible {
		t.Fatalf("minicpm5-2b at 1GB: known=%v status=%v, want known + eligible", known, status)
	}
	// At 128GB it must never be the suggested default (bigger models win).
	if m := RecommendModelForRAM(128 * testGB); m.Name == "minicpm5-2b" {
		t.Fatal("minicpm5-2b should not be the suggested default on a 128GB machine")
	}
}

// TestLFM3VLInCatalog pins LFM3-VL-2B's placement: a ~1.6GB vision model
// that fits anywhere (MinRAMSelect 0) and is the suggested default on
// every tier below 24GB, where qwen3.5-9b takes over.
func TestLFM3VLInCatalog(t *testing.T) {
	for _, ram := range []uint64{4, 8, 16, 23} {
		if m := RecommendModelForRAM(ram * testGB); m.Name != "lfm3-vl-2b" {
			t.Fatalf("lfm3-vl-2b should be the suggested default at %dGB (got %s)", ram, m.Name)
		}
		status, known := SelectableForRAM("lfm3-vl-2b", ram*testGB)
		if !known || status != TierSuggested {
			t.Fatalf("lfm3-vl-2b at %dGB: known=%v status=%v, want known + suggested", ram, known, status)
		}
	}
	for _, ram := range []uint64{24, 64} {
		status, known := SelectableForRAM("lfm3-vl-2b", ram*testGB)
		if !known || status != TierEligible {
			t.Fatalf("lfm3-vl-2b at %dGB: known=%v status=%v, want known + eligible", ram, known, status)
		}
	}
}

// The adapter is what makes LFM3 the sub-24GB default, so the entry must
// name one, and the file it names must be one the merge-at-load loader
// discovers (lora_*.safetensors) — the two are written in different
// packages and would otherwise drift apart silently, shipping the base
// model under a tuned model's numbers.
func TestCatalogAdapterFitsLoader(t *testing.T) {
	byName := map[string]CatalogModel{}
	for _, m := range ModelCatalog {
		byName[m.Name] = m
	}
	lfm3 := byName["lfm3-vl-2b"]
	a := lfm3.Adapter
	if a == nil {
		t.Fatal("lfm3-vl-2b must ship the sprout adapter: without it the model is 8/9 agentic and not the default")
	}
	if a.HFRepo == "" || !filepath.IsLocal(filepath.FromSlash(a.File)) {
		t.Fatalf("adapter source incomplete or non-local path: %+v", a)
	}
	if base := filepath.Base(a.File); !strings.HasPrefix(base, "lora_") || filepath.Ext(base) != ".safetensors" {
		t.Fatalf("adapter file %q is not lora_*.safetensors; the merge-at-load loader would not find it", a.File)
	}
	if len(a.SHA256) != 64 || strings.ToLower(a.SHA256) != a.SHA256 {
		t.Fatalf("adapter SHA256 must be 64 lowercase hex chars, got %q", a.SHA256)
	}
	for _, m := range ModelCatalog {
		if m.Adapter != nil && m.Name != lfm3.Name {
			t.Errorf("%s also names an adapter; this test is the only pin on that, extend it", m.Name)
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
		{1 * testGB, "lfm3-vl-2b"},
		{4 * testGB, "lfm3-vl-2b"},
		{8 * testGB, "lfm3-vl-2b"},
		{16 * testGB, "lfm3-vl-2b"},
		{24 * testGB, "qwen3.5-9b"},
		{32 * testGB, "qwen3.5-9b"},
		{40 * testGB, "qwen3.5-9b"},
		{48 * testGB, "inkling-2-mini"},  // the high-quality pick from 48GB
		{128 * testGB, "inkling-2-mini"}, // qwen3.8-27b is explicit only
	}
	for _, tc := range cases {
		m := RecommendModelForRAM(tc.ram)
		if m.Name != tc.want {
			t.Fatalf("RecommendModelForRAM(%dGB) = %s, want %s", tc.ram/testGB, m.Name, tc.want)
		}
	}
}

// TestTieredCatalogForRAM locks in the exact suggested/eligible/stretch/
// blocked matrix: <8GB suggested=lfm3-vl-2b with minicpm5-2b and
// gemma4-e2b eligible, no stretch; 8-16GB suggested=lfm3-vl-2b with
// qwen3.5-4b eligible (it shares the 2B's threshold; list order keeps
// LFM3 the default); 16-24GB the same plus qwen3.5-9b as the stretch;
// 24-32GB suggested=qwen3.5-9b no stretch; 32-48GB suggested=qwen3.5-9b
// with inkling-2-mini, qwen3.6-35b-a3b and qwen3.8-27b as stretch picks;
// 48GB+ suggested=inkling-2-mini with qwen3.6-35b-a3b eligible (same
// threshold, so a safe alternative — the speed pick) and qwen3.8-27b
// stretch (explicit only, never suggested). Anything smaller than
// suggested is always a selectable (eligible) downgrade, never blocked —
// only tiers beyond the one-up stretch are genuinely blocked.
func TestTieredCatalogForRAM(t *testing.T) {
	cases := []struct {
		name   string
		ram    uint64
		expect map[string]TierStatus
	}{
		{"4gb", 4 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "lfm3-vl-2b": TierSuggested, "qwen3.5-4b": TierBlocked, "qwen3.5-9b": TierBlocked, "qwen3.6-35b-a3b": TierBlocked,
		}},
		{"8gb", 8 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "lfm3-vl-2b": TierSuggested, "qwen3.5-4b": TierEligible, "qwen3.5-9b": TierBlocked, "qwen3.6-35b-a3b": TierBlocked,
		}},
		{"12gb", 12 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "lfm3-vl-2b": TierSuggested, "qwen3.5-4b": TierEligible, "qwen3.5-9b": TierBlocked, "qwen3.6-35b-a3b": TierBlocked,
		}},
		{"16gb", 16 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "lfm3-vl-2b": TierSuggested, "qwen3.5-4b": TierEligible, "qwen3.5-9b": TierStretch, "qwen3.6-35b-a3b": TierBlocked,
		}},
		{"20gb", 20 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "lfm3-vl-2b": TierSuggested, "qwen3.5-4b": TierEligible, "qwen3.5-9b": TierStretch, "qwen3.6-35b-a3b": TierBlocked,
		}},
		{"24gb", 24 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "lfm3-vl-2b": TierEligible, "qwen3.5-4b": TierEligible, "qwen3.5-9b": TierSuggested, "qwen3.6-35b-a3b": TierBlocked,
		}},
		{"28gb", 28 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "lfm3-vl-2b": TierEligible, "qwen3.5-4b": TierEligible, "qwen3.5-9b": TierSuggested, "qwen3.6-35b-a3b": TierBlocked,
		}},
		{"32gb", 32 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "lfm3-vl-2b": TierEligible, "qwen3.5-4b": TierEligible, "qwen3.5-9b": TierSuggested, "qwen3.8-27b": TierStretch, "inkling-2-mini": TierStretch, "qwen3.6-35b-a3b": TierStretch,
		}},
		{"48gb", 48 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "lfm3-vl-2b": TierEligible, "qwen3.5-4b": TierEligible, "qwen3.5-9b": TierEligible, "qwen3.8-27b": TierStretch, "inkling-2-mini": TierSuggested, "qwen3.6-35b-a3b": TierEligible,
		}},
		{"128gb", 128 * testGB, map[string]TierStatus{
			"minicpm5-2b": TierEligible, "gemma4-e2b": TierEligible, "lfm3-vl-2b": TierEligible, "qwen3.5-4b": TierEligible, "qwen3.5-9b": TierEligible, "qwen3.8-27b": TierStretch, "inkling-2-mini": TierSuggested, "qwen3.6-35b-a3b": TierEligible,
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
	// On an 8GB machine: 4b is a selectable alternative to the suggested
	// 2B, 9b is blocked outright.
	status, known := SelectableForRAM("qwen3.5-4b", 8*testGB)
	if !known || status != TierEligible {
		t.Fatalf("qwen3.5-4b at 8GB: got known=%v status=%v, want known=true status=eligible", known, status)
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

// TestSelectModelForRAMSameTierPeerBeatsSmaller: at 48GB with inkling-2-mini
// absent but qwen3.6-35b-a3b installed, the unattended pick is qwen3.6 —
// it shares the suggested tier's threshold, so it outranks the smaller
// installed 9B rather than being shadowed by it.
func TestSelectModelForRAMSameTierPeerBeatsSmaller(t *testing.T) {
	root := t.TempDir()
	for _, d := range []string{"qwen3.5-9b-4bit", "qwen3.6-35b-a3b-4bit"} {
		if err := os.MkdirAll(filepath.Join(root, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	m, err := SelectModelForRAM(root, 48*testGB)
	if err != nil || m.Name != "qwen3.6-35b-a3b" {
		t.Fatalf("got %v, %v; want qwen3.6-35b-a3b", m, err)
	}
}

// TestSelectModelForRAMPrefersTheMoE: from 48GB the installed high-quality
// MoEs are the pick over a smaller dense model (inkling first, as the
// suggested tier), and the explicit-only 27B never is.
func TestSelectModelForRAMPrefersTheMoE(t *testing.T) {
	root := t.TempDir()
	for _, d := range []string{"qwen3.5-9b-4bit", "qwen3.6-35b-a3b-4bit", "inkling-2-mini-4bit", "qwen3.8-27b-4bit"} {
		if err := os.MkdirAll(filepath.Join(root, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	for _, tc := range []struct {
		ram  uint64
		want string
	}{{32 * testGB, "qwen3.5-9b"}, {48 * testGB, "inkling-2-mini"}, {64 * testGB, "inkling-2-mini"}} {
		m, err := SelectModelForRAM(root, tc.ram)
		if err != nil || m.Name != tc.want {
			t.Errorf("%dGB: got %v, %v; want %s", tc.ram/testGB, m, err, tc.want)
		}
	}
}

// TestQwen4InCatalog pins Qwen4-35B-A3B's placement: explicit only, and
// needing 48GB — its weights are ~30 GiB resident (the n-gram embedding
// tables are 20B parameters), so 32GB machines cannot run it.
func TestQwen4InCatalog(t *testing.T) {
	var m *CatalogModel
	for i := range ModelCatalog {
		if ModelCatalog[i].Name == "qwen4-35b-a3b" {
			m = &ModelCatalog[i]
		}
	}
	if m == nil {
		t.Fatal("qwen4-35b-a3b not in catalog")
	}
	if !m.ExplicitOnly {
		t.Error("want ExplicitOnly: the model has no agentic-battery score yet")
	}
	if m.MinRAMSelect != 48*gb {
		t.Errorf("MinRAMSelect = %d, want 48GB", m.MinRAMSelect)
	}
	if m.HFRepo != "mlx-community/Qwen4-35B-A3B-4bit" {
		t.Errorf("HFRepo = %q", m.HFRepo)
	}
	// The download is 32.18 decimal GB, so just under 30 GiB.
	if want := uint64(31_000_000_000); m.DownloadBytes < want {
		t.Errorf("DownloadBytes = %d, want at least %d", m.DownloadBytes, want)
	}

	if status, known := SelectableForRAM("qwen4-35b-a3b", 32*testGB); !known || status != TierBlocked {
		t.Errorf("at 32GB: %v (known=%v), want blocked", status, known)
	}
	if status, known := SelectableForRAM("qwen4-35b-a3b", 48*testGB); !known || status != TierStretch {
		t.Errorf("at 48GB: %v (known=%v), want stretch (selectable by name)", status, known)
	}

	// Never the unattended pick, even as the only installed model.
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, m.Dir), 0o755); err != nil {
		t.Fatal(err)
	}
	if got, err := SelectModelForRAM(root, 64*testGB); err == nil {
		t.Fatalf("picked %s; an explicit-only model must not load unasked", got.Name)
	}
}

// TestServedModelCatalogModel pins the remote-server model->catalog mapping
// used to label what inference actually runs on. The matching is by
// case-insensitive substring of the served path, so several entries share a
// prefix ("qwen3.5-4b" vs "qwen3.5-9b"); the matcher must prefer the longest
// (most specific) candidate rather than the first in catalog order.
func TestServedModelCatalogModel(t *testing.T) {
	cases := []struct{ served, want string }{
		{"/home/u/dev/models/Qwen3.5-4B-Q4_K_M.gguf", "qwen3.5-4b"},
		{"/home/u/dev/models/Qwen3.5-9B-Q4_K_M.gguf", "qwen3.5-9b"},
		{"/home/u/dev/models/LFM3-VL-2B-Q8_0.gguf", "lfm3-vl-2b"},
		{"/home/u/dev/models/qwen3.6-35b-a3b-4bit/Qwen3.6-35B-A3B.gguf", "qwen3.6-35b-a3b"},
		{"", ""},
		{"/nonexistent/unknown-model.gguf", ""},
	}
	for _, tc := range cases {
		got := servedModelCatalogModel(tc.served)
		var name string
		if got != nil {
			name = got.Name
		}
		if name != tc.want {
			t.Errorf("servedModelCatalogModel(%q) = %q, want %q", tc.served, name, tc.want)
		}
	}
}
