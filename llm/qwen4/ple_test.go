//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"encoding/json"
	"os"
	"testing"
)

// The 4-bit text export's ple_embedding tables have these row counts.
var exportedTableSizes = []int64{
	10000019, 10000079, 10000103, 10000121,
	10000139, 10000141, 10000169, 10000189,
	10000223, 10000229, 10000247, 10000253,
	10000261, 10000271, 10000303, 10000339,
}

func TestNGramSizes(t *testing.T) {
	h := newNgramHash(&Config{
		VocabSize:          248320,
		NGramSize:          3,
		HeadsPerNGram:      8,
		NGramVocabSizeBase: 10_000_000,
		Seed:               1234,
	}, 0)
	if len(h.sizes) != len(exportedTableSizes) {
		t.Fatalf("got %d sizes, want %d", len(h.sizes), len(exportedTableSizes))
	}
	for i, want := range exportedTableSizes {
		if h.sizes[i] != want {
			t.Errorf("sizes[%d] = %d, want %d", i, h.sizes[i], want)
		}
	}
}

// ngramMultipliers must match the reference's _ngram_multipliers. The
// expected values come from running its formula directly:
// 2*(splitmix64(seed + GAMMA*(i+1)) % half) + 1.
func TestNGramMultipliers(t *testing.T) {
	const vocab = 248320
	for _, c := range []struct {
		seed uint64
		want []uint64
	}{
		{1234, []uint64{0x158eeb0ed789, 0x124a0230ff35, 0x752f6eb3ba7}},
		{1234 + 10007, []uint64{0x30c753607ad, 0x11f6f94c3293, 0x9c5173d4aa9}},
	} {
		got := ngramMultipliers(vocab, 3, c.seed)
		for i := range c.want {
			if got[i] != c.want[i] {
				t.Errorf("seed %d mults[%d] = %#x, want %#x", c.seed, i, got[i], c.want[i])
			}
			if got[i]%2 == 0 {
				t.Errorf("seed %d mults[%d] is even; must be odd", c.seed, i)
			}
		}
	}
}

func TestNGramRowsEOSRule(t *testing.T) {
	h := &ngramHash{ngram: 3, heads: 2, hpg: 1, sizes: []int64{97, 101}, eos: 7}
	h.mults = []uint64{3, 5, 11}
	// Tokens older than an EOS read as EOS.
	rows := h.rows([]int64{7, 9}, []int64{5})
	if len(rows) != 2 {
		t.Fatalf("got %d rows, want 2", len(rows))
	}
	// Head 0 reads the 2-gram hash (5, 9); head 1 reads the 3-gram hash, where
	// the token before the non-EOS 9 is the EOS 7.
	bigram := uint64(5)*3 ^ uint64(9)*5
	trigram := bigram ^ uint64(7)*11
	want := []int32{int32(bigram % 97), int32(trigram % 101)}
	if rows[0] != want[0] || rows[1] != want[1] {
		t.Errorf("rows = %v, want %v", rows, want)
	}
}

func TestLoadConfigExport(t *testing.T) {
	path := "/tmp/sprout/qwen4/dl/config.json"
	if _, err := os.Stat(path); err != nil {
		t.Skipf("export not downloaded: %v", err)
	}
	cfg, err := LoadConfig(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name string
		got  int
		want int
	}{
		{"hidden", cfg.HiddenSize, 2048},
		{"layers", cfg.NumHiddenLayers, 40},
		{"heads", cfg.NumAttentionHead, 16},
		{"kv_heads", cfg.NumKVHeads, 2},
		{"experts", cfg.NumExperts, 256},
		{"top_k", cfg.NumExpertsPerTok, 8},
		{"hc_count", cfg.HCCount, 4},
		{"hc_lowrank", cfg.HCLowrank, 256},
		{"ple_dim", cfg.PLEEmbedDim, 2048},
		{"vocab", cfg.VocabSize, 248320},
		{"seed", cfg.Seed, 1234},
	} {
		if c.got != c.want {
			t.Errorf("%s = %d, want %d", c.name, c.got, c.want)
		}
	}
	if len(cfg.PLELayerIDs) != 1 || cfg.PLELayerIDs[0] != 2 {
		t.Errorf("ple_layer_ids = %v, want [2]", cfg.PLELayerIDs)
	}
	if !cfg.hasPLE(1) || cfg.hasPLE(0) || cfg.hasPLE(2) {
		t.Errorf("hasPLE wrong for ple_layer_ids [2]")
	}
	if cfg.eosTokenID() != 248044 {
		t.Errorf("eos = %d, want 248044", cfg.eosTokenID())
	}
	if cfg.FullAttentionInterval != 4 {
		t.Errorf("full_attention_interval = %d, want 4", cfg.FullAttentionInterval)
	}
	var full int
	for i, lt := range cfg.LayerTypes {
		if lt == "full_attention" {
			full++
			if (i+1)%4 != 0 {
				t.Errorf("layer %d is full attention, expected i%%4==3", i)
			}
		}
	}
	if full != 10 {
		t.Errorf("%d full-attention layers, want 10", full)
	}
}

func TestEOSTokenIDList(t *testing.T) {
	c := &Config{}
	if err := json.Unmarshal([]byte(`{"eos_token_id": [248046, 248044]}`), c); err != nil {
		t.Fatal(err)
	}
	if got := c.eosTokenID(); got != 248046 {
		t.Errorf("eos = %d, want first of list (248046)", got)
	}
}
