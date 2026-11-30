//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package lfm3

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// writeConfig lays out a checkpoint directory with the given config.json
// and returns its path.
func writeConfig(t *testing.T, cfgJSON string) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// lfm3VLConfig is a trimmed copy of the LFM3-VL-2B config: every field the
// parser reads, none of the ones it ignores.
const lfm3VLConfig = `{
  "architectures": ["Lfm3VlForConditionalGeneration"],
  "model_type": "lfm3_vl",
  "bos_token_id": 124894, "eos_token_id": 124900, "pad_token_id": 124893,
  "image_token_id": 125030, "video_token_id": 125029,
  "vision_start_token_id": 125009, "vision_end_token_id": 125010,
  "projector_bias": true, "projector_hidden_act": "gelu",
  "projector_hidden_size": 4096, "projector_layer_norm_eps": 1e-6,
  "tie_word_embeddings": true,
  "quantization": {"group_size": 32, "bits": 4, "mode": "affine",
    "language_model.model.embed_tokens": {"group_size": 32, "bits": 8, "mode": "affine"}},
  "text_config": {
    "model_type": "lfm3", "hidden_size": 2048, "num_hidden_layers": 6,
    "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128,
    "intermediate_size": 7680, "vocab_size": 128000, "norm_eps": 1e-5,
    "conv_L_cache": 7, "conv_bias": false, "use_sandwich_norm": true,
    "sliding_window": 256,
    "layer_types": ["conv","conv","full_attention","conv","sliding_attention","conv"],
    "rope_parameters": {
      "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.5, "rope_type": "default"},
      "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}
    },
    "tie_word_embeddings": true,
    "bos_token_id": 124894, "eos_token_id": 124900, "pad_token_id": 124893
  },
  "vision_config": {
    "model_type": "lfm3_vl_vision", "hidden_size": 1024, "num_hidden_layers": 3,
    "num_attention_heads": 16, "num_key_value_heads": 8, "intermediate_size": 2560,
    "patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2,
    "in_channels": 3, "conv_kernel_size": 3, "norm_eps": 1e-5,
    "layer_types": ["conv","conv","full_attention"],
    "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"}
  }
}`

func TestLoadConfigLFM3VL(t *testing.T) {
	cfg, err := llm.LoadConfig(filepath.Join(writeConfig(t, lfm3VLConfig), "config.json"))
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.Arch != "lfm3" {
		t.Fatalf("arch %q, want lfm3", cfg.Arch)
	}
	checks := []struct {
		name string
		got  any
		want any
	}{
		{"prefix", cfg.WeightPrefix, "language_model.model."},
		{"hidden", cfg.HiddenSize, 2048},
		{"layers", cfg.NumLayers, 6},
		{"kv heads", cfg.NumKVHeads, 4},
		{"conv_L_cache", cfg.ConvLCache, 7},
		{"conv_bias", cfg.ConvBias, false},
		{"sandwich", cfg.UseSandwichNorm, true},
		{"gate", cfg.UseAttentionGate, true},
		{"window", cfg.SlidingWindow, 256},
		{"eps", cfg.RMSNormEPS, float32(1e-5)},
		{"theta", cfg.RopeTheta, float64(1e6)},
		{"partial rotary", cfg.PartialRotaryFactor, float32(0.5)},
		{"img token", cfg.ImageTokenID, 125030},
		{"vision start", cfg.VisionStartTokenID, 125009},
		{"vision end", cfg.VisionEndTokenID, 125010},
		{"proj hidden", cfg.ProjectorHiddenSize, 4096},
		{"proj bias", cfg.ProjectorBias, true},
		{"proj act", cfg.ProjectorHiddenAct, "gelu"},
		{"proj eps", cfg.ProjectorLNEps, float32(1e-6)},
		{"tie", cfg.UseTiedEmbeddings, true},
		{"bos", cfg.BOSTokenID, 124894},
		{"eos", cfg.EOSTokenID, 124900},
		{"quant bits", cfg.Quantization.Bits, 4},
		{"quant group", cfg.Quantization.GroupSize, 32},
	}
	for _, c := range checks {
		if c.got != c.want {
			t.Errorf("%s = %v, want %v", c.name, c.got, c.want)
		}
	}
	if len(cfg.LayerTypes) != 6 || cfg.LayerTypes[4] != "sliding_attention" {
		t.Errorf("layer types %v", cfg.LayerTypes)
	}
	if len(cfg.RopeParamsByType) != 2 {
		t.Fatalf("rope by type %v", cfg.RopeParamsByType)
	}
	if sl := cfg.RopeParamsByType["sliding_attention"]; sl.RopeTheta != 10000 || sl.PartialRotaryFactor != 0 {
		t.Errorf("sliding rope %+v", sl)
	}
	if fa := cfg.RopeParamsByType["full_attention"]; fa.RopeTheta != 1e6 || fa.PartialRotaryFactor != 0.5 {
		t.Errorf("full rope %+v", fa)
	}
	if cfg.VisionConfig == nil {
		t.Error("vision config not carried")
	}
}

// TestLoadConfigLFM3Text covers the text-only checkpoints (LFM3-1.7B):
// no wrapper, no vision_config, rope_parameters keyed by layer type.
func TestLoadConfigLFM3Text(t *testing.T) {
	cfgJSON := `{
	  "model_type": "lfm3", "hidden_size": 2048, "num_hidden_layers": 2,
	  "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128,
	  "vocab_size": 128000, "norm_eps": 1e-5, "conv_L_cache": 7,
	  "layer_types": ["conv", "full_attention"],
	  "rope_parameters": {"full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.5}},
	  "tie_word_embeddings": true
	}`
	cfg, err := llm.LoadConfig(filepath.Join(writeConfig(t, cfgJSON), "config.json"))
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.Arch != "lfm3" || cfg.VisionConfig != nil {
		t.Fatalf("arch %q vision %v", cfg.Arch, cfg.VisionConfig)
	}
	if cfg.PartialRotaryFactor != 0.5 || cfg.RopeTheta != 1e6 {
		t.Errorf("default rope: theta %v partial %v", cfg.RopeTheta, cfg.PartialRotaryFactor)
	}
	if cfg.ImageTokenID != 0 {
		t.Errorf("image token %d on a text model", cfg.ImageTokenID)
	}
}

func TestNewRejectsBadConfig(t *testing.T) {
	base := llm.ModelConfig{Arch: "lfm3", NumLayers: 2, LayerTypes: []string{"conv", "full_attention"}, ConvLCache: 7}
	short := base
	short.ConvLCache = 1
	if _, err := New(short, nil); err == nil {
		t.Error("conv_L_cache 1 accepted")
	}
	mismatch := base
	mismatch.LayerTypes = []string{"conv"}
	if _, err := New(mismatch, nil); err == nil {
		t.Error("layer_types/num_layers mismatch accepted")
	}
	if _, err := New(base, nil); err != nil {
		t.Errorf("valid config rejected: %v", err)
	}
}

// TestRopeTable pins the fast.rope period table: theta^(2i/hd) for the
// rotated half-dimensions and +inf (zero angle) for the NoPE tail.
func TestRopeTable(t *testing.T) {
	b, s := loadOrSkipBackend(t)
	m := &Model{backend: b, stream: s, cfg: llm.ModelConfig{HeadDim: 8}}
	const theta = 100.0

	tab, err := m.ropeTable(theta, 0.5, s)
	if err != nil {
		t.Fatal(err)
	}
	defer tab.Free()
	got, _ := tab.Float32Data()
	if len(got) != 4 {
		t.Fatalf("len %d, want 4", len(got))
	}
	for i, p := range got {
		want := math.Inf(1)
		if i < 2 {
			want = math.Pow(theta, float64(2*i)/8)
		}
		if math.IsInf(want, 1) {
			if !math.IsInf(float64(p), 1) {
				t.Errorf("tab[%d] = %v, want +Inf", i, p)
			}
		} else if math.Abs(float64(p)-want) > 1e-5 {
			t.Errorf("tab[%d] = %v, want %v", i, p, want)
		}
	}

	full, err := m.ropeTable(theta, 1.0, s)
	if err != nil {
		t.Fatal(err)
	}
	defer full.Free()
	all, _ := full.Float32Data()
	for i, p := range all {
		if math.IsInf(float64(p), 1) {
			t.Errorf("full table[%d] is Inf", i)
		}
	}
}

// TestBandMask pins the sliding-window causal mask: a query sees keys in
// [qPos-window+1, qPos] only.
func TestBandMask(t *testing.T) {
	b, s := loadOrSkipBackend(t)
	m := &Model{backend: b, stream: s, cfg: llm.ModelConfig{HeadDim: 8}}
	// 3 queries at positions 3..5, 6 keys at 0..5, window 2.
	mask, err := m.bandMask(tensor.Float32, 3, 6, 3, 2, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer mask.Free()
	got, _ := mask.Float32Data()
	neg := math.Inf(-1)
	want := []float64{
		neg, neg, 0, 0, neg, neg, // q3 sees k2,k3
		neg, neg, neg, 0, 0, neg, // q4 sees k3,k4
		neg, neg, neg, neg, 0, 0, // q5 sees k4,k5
	}
	for i, w := range want {
		g := float64(got[i])
		if math.IsInf(w, -1) {
			if !math.IsInf(g, -1) {
				t.Errorf("mask[%d] = %v, want -Inf", i, g)
			}
		} else if g != w {
			t.Errorf("mask[%d] = %v, want %v", i, g, w)
		}
	}
	// kvBase shifts the key positions: keys at 4,5 under a query at 5
	// with window 2 are both visible; at 3,4 only the second is.
	for _, tc := range []struct {
		base int
		want []bool
	}{{4, []bool{true, true}}, {3, []bool{false, true}}} {
		off, err := m.bandMask(tensor.Float32, 1, 2, 5, 2, tc.base)
		if err != nil {
			t.Fatal(err)
		}
		og, _ := off.Float32Data()
		off.Free()
		for j, vis := range tc.want {
			if got := og[j] == 0; got != vis {
				t.Errorf("base %d: key %d visible=%v, want %v", tc.base, j, got, vis)
			}
		}
	}
}

// TestGridPosition pins the merge-block ordering of the vision patches:
// rows are (block row, block col, dy, dx).
func TestGridPosition(t *testing.T) {
	// 4x4 grid, merge 2: 16 patches, 4 blocks of 2x2.
	type rc struct{ r, c int }
	want := []rc{
		{0, 0}, {0, 1}, {1, 0}, {1, 1}, // block (0,0)
		{0, 2}, {0, 3}, {1, 2}, {1, 3}, // block (0,1)
		{2, 0}, {2, 1}, {3, 0}, {3, 1}, // block (1,0)
		{2, 2}, {2, 3}, {3, 2}, {3, 3}, // block (1,1)
	}
	for i, w := range want {
		r, c := gridPosition(i, 4, 2)
		if r != w.r || c != w.c {
			t.Errorf("gridPosition(%d) = (%d,%d), want (%d,%d)", i, r, c, w.r, w.c)
		}
	}
}

// TestVisionRopeTables checks the axial table against the reference's
// construction: freqs theta^(-2i/32) for i<16, angles [h*f | w*f]
// duplicated, cos/sin.
func TestVisionRopeTables(t *testing.T) {
	b, s := loadOrSkipBackend(t)
	v := &visionTower{headDim: 64, merge: 2}
	spatial := v.headDim / 2
	v.ropeFreqs = make([]float32, spatial/2)
	for i := range v.ropeFreqs {
		v.ropeFreqs[i] = float32(math.Pow(1e6, -float64(2*i)/float64(spatial)))
	}
	cos, sin, err := v.visionRopeTables(4, 4, b, s)
	if err != nil {
		t.Fatal(err)
	}
	defer cos.Free()
	defer sin.Free()
	cosF, _ := cos.Float32Data()
	sinF, _ := sin.Float32Data()
	hd := v.headDim
	nf := len(v.ropeFreqs)
	// Position 1 is (row 0, col 1).
	const pos = 1
	for j := 0; j < nf; j++ {
		wAng := float64(v.ropeFreqs[j])
		hAng := 0.0
		check := func(name string, got []float32, idx int, want float64) {
			if math.Abs(float64(got[pos*hd+idx])-want) > 1e-5 {
				t.Errorf("%s[%d] = %v, want %v", name, idx, got[pos*hd+idx], want)
			}
		}
		check("cos", cosF, j, math.Cos(hAng))
		check("cos", cosF, nf+j, math.Cos(wAng))
		check("cos", cosF, hd/2+j, math.Cos(hAng))
		check("cos", cosF, hd/2+nf+j, math.Cos(wAng))
		check("sin", sinF, j, math.Sin(hAng))
		check("sin", sinF, nf+j, math.Sin(wAng))
		check("sin", sinF, hd/2+nf+j, math.Sin(wAng))
	}
}

// loadOrSkipBackend returns a GPU backend when one is registered.
func loadOrSkipBackend(t *testing.T) (tensor.Backend, tensor.Stream) {
	t.Helper()
	b, s := testBackend(t)
	t.Cleanup(s.Free)
	return b, s
}
