//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"encoding/json"
	"fmt"
	"os"
)

// textConfig is the `text_config` section of an Inkling 2 Mini config.json.
// The model is a looped MoE decoder; every field the forward pass needs is
// carried here rather than in llm.ModelConfig, because the loop, message and
// block-residual machinery has no analogue in the shared decoder config.
type textConfig struct {
	ModelType  string `json:"model_type"`
	TorchDType string `json:"torch_dtype"`

	HiddenSize        int     `json:"hidden_size"`
	NumHiddenLayers   int     `json:"num_hidden_layers"`
	VocabSize         int     `json:"vocab_size"`
	UnpaddedVocabSize int     `json:"unpadded_vocab_size"`
	NumAttentionHeads int     `json:"num_attention_heads"`
	NumKVHeads        int     `json:"num_key_value_heads"`
	HeadDim           int     `json:"head_dim"`
	RMSNormEPS        float64 `json:"rms_norm_eps"`

	// Relative position bias: a learned bank of bias-vs-distance profiles,
	// mixed per token and per head.
	DRel      int `json:"d_rel"`
	RelExtent int `json:"rel_extent"`

	// Log scaling stretches Q/K (and relative states) as context grows past
	// log_scaling_n_floor. Full-attention layers only.
	LogScalingNFloor int     `json:"log_scaling_n_floor"`
	LogScalingAlpha  float64 `json:"log_scaling_alpha"`

	// Per-head L2 clip thresholds.
	QKL2ClipThreshold  float64 `json:"qk_l2_clip_threshold"`
	RelL2ClipThreshold float64 `json:"rel_l2_clip_threshold"`

	// local_layer_ids lists the sliding-window layers; the rest are full
	// attention. Every 6-layer block has five local layers and one full.
	LocalLayerIDs []int `json:"local_layer_ids"`

	SConvKernelSize int `json:"sconv_kernel_size"`

	FinalLogitSoftcapping float64 `json:"final_logit_softcapping"`

	// Sliding-window attention geometry. Equal to the full-attention geometry
	// on this checkpoint, but read separately because the config declares it.
	SWAHeadDim    int `json:"swa_head_dim"`
	SWANumHeads   int `json:"swa_num_attention_heads"`
	SWANumKVHeads int `json:"swa_num_key_value_heads"`
	SlidingWindow int `json:"sliding_window_size"`

	// Attention-residual blocks: a layer whose index is a multiple of this
	// starts a new block, and later layers attend over the block snapshots.
	NLayersPerAttnResBlock int `json:"n_layers_per_attn_res_block"`

	// MoE.
	NRoutedExperts   int     `json:"n_routed_experts"`
	NumExpertsPerTok int     `json:"num_experts_per_tok"`
	NSharedExperts   int     `json:"n_shared_experts"`
	IntermediateSize int     `json:"intermediate_size"`
	MLPGateSoftcap   float64 `json:"mlp_gate_softcap"`
	MLPUpSoftcap     float64 `json:"mlp_up_softcap"`
	RouteScale       float64 `json:"route_scale"`
	UseGateBias      bool    `json:"use_gate_bias"`

	LoopConfig loopConfig `json:"loop_config"`

	// Vision is the tower's slice of the config; nil on text-only
	// checkpoints.
	Vision *visionConfig
}

// loopConfig describes the repeated core: layers [core_start, core_end) run
// num_passes times, each pass starting from the same pre-loop state and
// exchanging messages with the previous pass.
type loopConfig struct {
	CoreStart int  `json:"core_start"`
	CoreEnd   int  `json:"core_end"`
	NumPasses int  `json:"num_passes"`
	GateRank  int  `json:"gate_rank"`
	IsVarLoop bool `json:"is_varloop"`
}

// quantConfig is the mlx-lm quantization section.
type quantConfig struct {
	GroupSize int    `json:"group_size"`
	Bits      int    `json:"bits"`
	Mode      string `json:"mode"`
}

// hfConfig is the outer config.json. The text model lives under text_config;
// the outer wrapper only supplies the vocabulary-level settings shared with
// the vision tower and the quantization block.
type hfConfig struct {
	Architectures []string        `json:"architectures"`
	ModelType     string          `json:"model_type"`
	EOSTokenID    json.RawMessage `json:"eos_token_id"`
	Quantization  *quantConfig    `json:"quantization"`
	TextConfig    *textConfig     `json:"text_config"`
	VisionConfig  *visionConfig   `json:"vision_config"`
}

// visionConfig is the vision tower's slice of config.json (the reference's
// VisionArgs).
type visionConfig struct {
	// ImageTokenID is the placeholder token the processor writes for each
	// image token; the checkpoint's config omits it, so it defaults to the
	// reference's 200054.
	ImageTokenID        int     `json:"image_token_id"`
	HiddenSize          int     `json:"hidden_size"`
	NumLayers           int     `json:"num_hidden_layers"`
	NumHeads            int     `json:"num_attention_heads"`
	NumChannels         int     `json:"num_channels"`
	PatchSize           int     `json:"native_patch_size"`
	MergeSize           int     `json:"adapter_merge_size"`
	PosembGridSize      int     `json:"posemb_grid_size"`
	ProjectionHiddenDim int     `json:"projection_hidden_dim"`
	ProjectorBias       bool    `json:"projector_bias"`
	MLPRatio            float64 `json:"mlp_ratio"`
	LayerNormEps        float64 `json:"layer_norm_eps"`
	RopeTheta           float64 `json:"rope_theta"`
}

// Config is the resolved configuration the forward pass reads.
type Config struct {
	textConfig

	// LocalLayer is indexed by physical layer; true means sliding-window.
	LocalLayer []bool

	// CoreStart/CoreEnd/NumPasses are promoted for readability.
	CoreStart int
	CoreEnd   int
	NumPasses int
	GateRank  int

	Quantization *quantConfig

	EOSTokenID int

	// WeightPrefix is the safetensors key prefix for the language model.
	WeightPrefix string
}

// LoadConfig reads an Inkling 2 Mini config.json.
func LoadConfig(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read config: %w", err)
	}

	var raw hfConfig
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("parse config: %w", err)
	}
	if raw.TextConfig == nil {
		return nil, fmt.Errorf("config has no text_config: not an Inkling 2 checkpoint")
	}

	cfg := &Config{
		textConfig:   *raw.TextConfig,
		CoreStart:    raw.TextConfig.LoopConfig.CoreStart,
		CoreEnd:      raw.TextConfig.LoopConfig.CoreEnd,
		NumPasses:    raw.TextConfig.LoopConfig.NumPasses,
		GateRank:     raw.TextConfig.LoopConfig.GateRank,
		Quantization: raw.Quantization,
		EOSTokenID:   eosTokenID(raw.EOSTokenID),
		WeightPrefix: "model.language_model.",
	}

	cfg.Vision = raw.VisionConfig
	if cfg.Vision != nil {
		if cfg.Vision.ImageTokenID == 0 {
			cfg.Vision.ImageTokenID = 200054
		}
		if cfg.Vision.NumChannels == 0 {
			cfg.Vision.NumChannels = 3
		}
	}

	if cfg.HeadDim == 0 {
		cfg.HeadDim = cfg.HiddenSize / cfg.NumAttentionHeads
	}
	if cfg.NumKVHeads == 0 {
		cfg.NumKVHeads = cfg.NumAttentionHeads
	}
	if cfg.SWAHeadDim == 0 {
		cfg.SWAHeadDim = cfg.HeadDim
	}
	if cfg.SWANumHeads == 0 {
		cfg.SWANumHeads = cfg.NumAttentionHeads
	}
	if cfg.SWANumKVHeads == 0 {
		cfg.SWANumKVHeads = cfg.NumKVHeads
	}
	if cfg.RelExtent == 0 {
		cfg.RelExtent = cfg.SlidingWindow
	}
	if cfg.NumPasses == 0 {
		cfg.NumPasses = 1
	}

	if len(cfg.LocalLayerIDs) > 0 {
		cfg.LocalLayer = make([]bool, cfg.NumHiddenLayers)
		for _, id := range cfg.LocalLayerIDs {
			if id >= 0 && id < cfg.NumHiddenLayers {
				cfg.LocalLayer[id] = true
			}
		}
	}

	if err := cfg.validate(); err != nil {
		return nil, err
	}
	return cfg, nil
}

func (c *Config) validate() error {
	switch {
	case c.NumHiddenLayers <= 0:
		return fmt.Errorf("inkling2: num_hidden_layers is %d", c.NumHiddenLayers)
	case c.HiddenSize <= 0:
		return fmt.Errorf("inkling2: hidden_size is %d", c.HiddenSize)
	case c.CoreStart < 0 || c.CoreEnd > c.NumHiddenLayers || c.CoreStart >= c.CoreEnd:
		return fmt.Errorf("inkling2: loop core [%d,%d) is outside 0..%d",
			c.CoreStart, c.CoreEnd, c.NumHiddenLayers)
	case c.NumPasses < 1:
		return fmt.Errorf("inkling2: loop num_passes is %d", c.NumPasses)
	case c.NLayersPerAttnResBlock <= 0:
		return fmt.Errorf("inkling2: n_layers_per_attn_res_block is %d", c.NLayersPerAttnResBlock)
	case c.NumAttentionHeads <= 0:
		return fmt.Errorf("inkling2: num_attention_heads is %d", c.NumAttentionHeads)
	case c.NRoutedExperts <= 0:
		return fmt.Errorf("inkling2: n_routed_experts is %d", c.NRoutedExperts)
	}
	return nil
}

// isLoopLayer reports whether physical layer i is part of the repeated core.
func (c *Config) isLoopLayer(i int) bool {
	return i >= c.CoreStart && i < c.CoreEnd
}

// isBlockBoundary reports whether layer i starts a new attention-residual
// block. A boundary layer's attention output is not added to the running
// residual; it is appended to the block snapshots instead.
func (c *Config) isBlockBoundary(i int) bool {
	return i%c.NLayersPerAttnResBlock == 0
}

// numBlockSnapshots returns how many block snapshots exist after the pre-loop
// layers, which is what the block-residual attention reads.
func (c *Config) numBlockSnapshots() int {
	n := 0
	for i := 0; i < c.CoreStart; i++ {
		if c.isBlockBoundary(i) {
			n++
		}
	}
	return n
}

func eosTokenID(raw json.RawMessage) int {
	if len(raw) == 0 {
		return 0
	}
	var i int
	if json.Unmarshal(raw, &i) == nil {
		return i
	}
	var arr []int
	if json.Unmarshal(raw, &arr) == nil && len(arr) > 0 {
		return arr[0]
	}
	return 0
}
