//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// Config is the Qwen4 text decoder's config.json. The hyper-connection, PLE
// and indexer settings have no place on llm.ModelConfig, so the architecture
// reads its own copy from the model directory.
type Config struct {
	ModelType         string  `json:"model_type"`
	HiddenSize        int     `json:"hidden_size"`
	NumHiddenLayers   int     `json:"num_hidden_layers"`
	NumAttentionHead  int     `json:"num_attention_heads"`
	NumKVHeads        int     `json:"num_key_value_heads"`
	HeadDim           int     `json:"head_dim"`
	VocabSize         int     `json:"vocab_size"`
	RMSNormEPS        float64 `json:"rms_norm_eps"`
	MaxPositionEmbed  int     `json:"max_position_embeddings"`
	TieWordEmbeddings bool    `json:"tie_word_embeddings"`

	LayerTypes            []string `json:"layer_types"`
	FullAttentionInterval int      `json:"full_attention_interval"`

	LinearNumKeyHeads   int `json:"linear_num_key_heads"`
	LinearNumValueHeads int `json:"linear_num_value_heads"`
	LinearKeyHeadDim    int `json:"linear_key_head_dim"`
	LinearValueHeadDim  int `json:"linear_value_head_dim"`
	LinearConvKernelDim int `json:"linear_conv_kernel_dim"`
	OutputGateType      string

	NumExperts            int `json:"num_experts"`
	NumExpertsPerTok      int `json:"num_experts_per_tok"`
	MoEIntermediateSize   int `json:"moe_intermediate_size"`
	SharedExpertInterSize int `json:"shared_expert_intermediate_size"`

	// Hyper-connections.
	HCCount   int `json:"hc_count"`
	HCLowrank int `json:"hc_lowrank"`

	// PLE n-gram embedding.
	PLELayerIDs        []int `json:"ple_layer_ids"`
	NGramSize          int   `json:"ngram_size"`
	HeadsPerNGram      int   `json:"heads_per_ngram"`
	NGramVocabSizeBase int   `json:"ngram_vocab_size_base"`
	PLEEmbedDim        int   `json:"ple_embed_dim"`
	PLEConvKernelSize  int   `json:"ple_conv_kernel_size"`
	Seed               int   `json:"seed"`

	// QSA indexer.
	IndexerNHeads      int `json:"indexer_n_heads"`
	IndexerKVHeads     int `json:"indexer_kv_heads"`
	IndexerHeadDim     int `json:"indexer_head_dim"`
	IndexerBudget      int `json:"indexer_budget"`
	IndexerCompressRat int `json:"indexer_compress_ratio"`

	RopeParameters ropeParameters  `json:"rope_parameters"`
	EOSTokenID     json.RawMessage `json:"eos_token_id"`
	BOSTokenID     int             `json:"bos_token_id"`
}

type ropeParameters struct {
	RopeTheta           float64 `json:"rope_theta"`
	PartialRotaryFactor float32 `json:"partial_rotary_factor"`
	MRopeSection        []int   `json:"mrope_section"`
	MRopeInterleaved    bool    `json:"mrope_interleaved"`
}

// nGramHeads is the number of hash tables: one group per n-gram order below ngram_size.
func (c *Config) nGramHeads() int { return (c.NGramSize - 1) * c.HeadsPerNGram }

// headDimNGram is the width of one hash table's rows.
func (c *Config) nGramHeadDim() int { return c.PLEEmbedDim / c.nGramHeads() }

// isLinear reports whether layer i is a Gated DeltaNet layer.
func (c *Config) isLinear(i int) bool {
	if i < len(c.LayerTypes) {
		return c.LayerTypes[i] == "linear_attention"
	}
	return (i+1)%c.FullAttentionInterval != 0
}

// hasPLE reports whether layer i carries the n-gram embedding.
func (c *Config) hasPLE(i int) bool {
	for _, id := range c.PLELayerIDs {
		if id == i+1 {
			return true
		}
	}
	return false
}

// LoadConfig reads config.json from dir. A multimodal wrapper's text_config
// is unwrapped; its quantization block stays with llm.ModelConfig.
func LoadConfig(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("qwen4: read config: %w", err)
	}
	var raw struct {
		ModelType  string  `json:"model_type"`
		TextConfig *Config `json:"text_config"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("qwen4: parse config: %w", err)
	}
	cfg := raw.TextConfig
	if cfg == nil {
		cfg = &Config{}
		if err := json.Unmarshal(data, cfg); err != nil {
			return nil, fmt.Errorf("qwen4: parse config: %w", err)
		}
	}
	if cfg.ModelType == "" {
		cfg.ModelType = raw.ModelType
	}
	if len(cfg.LayerTypes) == 0 {
		k := cfg.FullAttentionInterval
		if k <= 0 {
			k = 4
		}
		cfg.LayerTypes = make([]string, cfg.NumHiddenLayers)
		for i := range cfg.LayerTypes {
			if (i+1)%k == 0 {
				cfg.LayerTypes[i] = "full_attention"
			} else {
				cfg.LayerTypes[i] = "linear_attention"
			}
		}
	}
	if cfg.OutputGateType == "" {
		cfg.OutputGateType = "sigmoid"
	}
	if cfg.Seed == 0 {
		cfg.Seed = 1234
	}
	if cfg.PLEConvKernelSize == 0 {
		cfg.PLEConvKernelSize = 4
	}
	if cfg.LinearConvKernelDim == 0 {
		cfg.LinearConvKernelDim = 4
	}
	return cfg, nil
}

// Load reads a checkpoint directory and returns the model with weights.
func Load(dir string, b tensor.Backend, s tensor.Stream) (*Model, error) {
	path := filepath.Join(dir, "config.json")
	own, err := LoadConfig(path)
	if err != nil {
		return nil, err
	}
	engCfg, err := llm.LoadConfig(path)
	if err != nil {
		return nil, err
	}
	engCfg.ModelDir = dir
	m := newModel(own, engCfg, b)
	m.SetStream(s)
	if err := m.InitWeights(filepath.Join(dir, "model.safetensors"), s); err != nil {
		m.FreeWeights()
		return nil, err
	}
	return m, nil
}

// toModelConfig maps the decoder config onto the engine's shared struct.
func (c *Config) toModelConfig(dir string, quant *llm.QuantConfig) llm.ModelConfig {
	return llm.ModelConfig{
		Arch:                  "qwen4_moe_text",
		VocabSize:             c.VocabSize,
		HiddenSize:            c.HiddenSize,
		NumLayers:             c.NumHiddenLayers,
		NumHeads:              c.NumAttentionHead,
		NumKVHeads:            c.NumKVHeads,
		HeadDim:               c.HeadDim,
		RMSNormEPS:            float32(c.RMSNormEPS),
		RopeTheta:             c.RopeParameters.RopeTheta,
		BOSTokenID:            c.BOSTokenID,
		EOSTokenID:            c.eosTokenID(),
		UseTiedEmbeddings:     c.TieWordEmbeddings,
		MaxPosition:           c.MaxPositionEmbed,
		Quantization:          quant,
		FullAttentionInterval: c.FullAttentionInterval,
		LinearNumKeyHeads:     c.LinearNumKeyHeads,
		LinearNumValueHeads:   c.LinearNumValueHeads,
		LinearKeyHeadDim:      c.LinearKeyHeadDim,
		LinearValueHeadDim:    c.LinearValueHeadDim,
		LinearConvKernelDim:   c.LinearConvKernelDim,
		PartialRotaryFactor:   c.RopeParameters.PartialRotaryFactor,
		MRopeSection:          c.RopeParameters.MRopeSection,
		MRopeInterleaved:      c.RopeParameters.MRopeInterleaved,
		NumExperts:            c.NumExperts,
		NumExpertsPerTok:      c.NumExpertsPerTok,
		MoEIntermediateSize:   c.MoEIntermediateSize,
		SharedExpertInterSize: c.SharedExpertInterSize,
		NormTopkProb:          true,
		WeightPrefix:          "model.",
		LayerTypes:            c.LayerTypes,
		ModelDir:              dir,
	}
}

func (c *Config) eosTokenID() int {
	var one int
	if json.Unmarshal(c.EOSTokenID, &one) == nil {
		return one
	}
	var many []int
	if json.Unmarshal(c.EOSTokenID, &many) == nil && len(many) > 0 {
		return many[0]
	}
	return 0
}
