//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package llm

import (
	"encoding/json"
	"fmt"
	"os"

	"github.com/sprout-foundry/sinter/tensor"
)

// hfConfig is the raw HuggingFace config.json structure. Only fields used by
// supported architectures are included; unknown fields are silently ignored.
type hfConfig struct {
	Architectures     []string        `json:"architectures"`
	ModelType         string          `json:"model_type"`
	HiddenSize        int             `json:"hidden_size"`
	IntermediateSize  int             `json:"intermediate_size"`
	NumHiddenLayers   int             `json:"num_hidden_layers"`
	NumAttentionHeads int             `json:"num_attention_heads"`
	NumKVHeads        int             `json:"num_key_value_heads"`
	HeadDim           int             `json:"head_dim"`
	RMSNormEPS        float64         `json:"rms_norm_eps"`
	NormEPS           float64         `json:"norm_eps"`
	RopeTheta         float64         `json:"rope_theta"`
	VocabSize         int             `json:"vocab_size"`
	BOSTokenID        int             `json:"bos_token_id"`
	EOSTokenID        json.RawMessage `json:"eos_token_id"`
	TieWordEmbeddings bool            `json:"tie_word_embeddings"`
	AttentionBias     bool            `json:"attention_bias"`
	MaxPositionEmbeds int             `json:"max_position_embeddings"`
	Quantization      *quantConfig    `json:"quantization"`

	// Hybrid linear-attention fields (Qwen3.5 / Qwen3-Next style).
	FullAttentionInterval int  `json:"full_attention_interval"`
	LinearNumKeyHeads     int  `json:"linear_num_key_heads"`
	LinearNumValueHeads   int  `json:"linear_num_value_heads"`
	LinearKeyHeadDim      int  `json:"linear_key_head_dim"`
	LinearValueHeadDim    int  `json:"linear_value_head_dim"`
	LinearConvKernelDim   int  `json:"linear_conv_kernel_dim"`
	AttnOutputGate        bool `json:"attn_output_gate"`
	MTPNumHiddenLayers    int  `json:"mtp_num_hidden_layers"`
	MTPUseDedicatedEmbeds bool `json:"mtp_use_dedicated_embeddings"`

	// MoE fields (Qwen3.6-35B-A3B and similar MoE models)
	NumExperts            int  `json:"num_experts"`
	NumExpertsPerTok      int  `json:"num_experts_per_tok"`
	MoEIntermediateSize   int  `json:"moe_intermediate_size"`
	SharedExpertInterSize int  `json:"shared_expert_intermediate_size"`
	NormTopkProb          bool `json:"norm_topk_prob"`

	LayerTypes     []string        `json:"layer_types"`
	FullAttnIdxs   []int           `json:"full_attn_idxs"`
	RopeParameters json.RawMessage `json:"rope_parameters"` // flat (qwen3_5) or keyed by layer type (lfm3), decoded below

	// Gemma4 fields
	GlobalHeadDim           int            `json:"global_head_dim"`
	NumGlobalKVHeads        int            `json:"num_global_key_value_heads"`
	SlidingWindow           int            `json:"sliding_window"`
	SlidingWindowPattern    int            `json:"sliding_window_pattern"`
	NumKVSharedLayers       int            `json:"num_kv_shared_layers"`
	HiddenSizePerLayerInput int            `json:"hidden_size_per_layer_input"`
	VocabSizePerLayerInput  int            `json:"vocab_size_per_layer_input"`
	FinalLogitSoftcapping   float64        `json:"final_logit_softcapping"`
	UseDoubleWideMLP        bool           `json:"use_double_wide_mlp"`
	AttentionKEqV           bool           `json:"attention_k_eq_v"`
	RopeTraditional         bool           `json:"rope_traditional"`
	FullAttnRopeParams      map[string]any `json:"-"` // parsed from rope_parameters dict
	SlidingAttnRopeParams   map[string]any `json:"-"`

	// LFM3 fields. rope_parameters is keyed by layer type there
	// (full_attention / sliding_attention), each with its own theta.
	ConvLCache          int              `json:"conv_L_cache"`
	ConvBias            bool             `json:"conv_bias"`
	UseSandwichNorm     bool             `json:"use_sandwich_norm"`
	UseAttentionGate    bool             `json:"use_attention_gate"`
	ImageTokenID        int              `json:"image_token_id"`
	VisionStartTokenID  int              `json:"vision_start_token_id"`
	VisionEndTokenID    int              `json:"vision_end_token_id"`
	ProjectorHiddenSize int              `json:"projector_hidden_size"`
	ProjectorBias       bool             `json:"projector_bias"`
	ProjectorHiddenAct  string           `json:"projector_hidden_act"`
	ProjectorLNEps      float64          `json:"projector_layer_norm_eps"`
	VisionConfig        *json.RawMessage `json:"vision_config"`

	// TextConfig carries the nested text-model config for multimodal
	// wrappers (e.g. qwen3_5 wraps qwen3_5_text).
	TextConfig *json.RawMessage `json:"text_config"`
}

// ropeParams is the `rope_parameters` section of Qwen3.5 and LFM3 configs.
type ropeParams struct {
	PartialRotaryFactor float32 `json:"partial_rotary_factor"`
	RopeTheta           float64 `json:"rope_theta"`
	MRopeSection        []int   `json:"mrope_section"`
	MRopeInterleaved    bool    `json:"mrope_interleaved"`
	RopeType            string  `json:"rope_type"`
}

// quantConfig is the mlx-lm quantization section of config.json (present on
// pre-quantized models like mlx-community/Qwen3-0.6B-4bit).
type quantConfig struct {
	GroupSize int    `json:"group_size"`
	Bits      int    `json:"bits"`
	Mode      string `json:"mode"`
}

// LoadConfig reads a HuggingFace config.json and returns a ModelConfig.
// The architecture is inferred from the model_type field. Multimodal
// wrappers (qwen3_5 etc.) are unwrapped to their nested text_config.
func LoadConfig(path string) (ModelConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return ModelConfig{}, fmt.Errorf("read config: %w", err)
	}

	var raw hfConfig
	if err := json.Unmarshal(data, &raw); err != nil {
		return ModelConfig{}, fmt.Errorf("parse config: %w", err)
	}

	// Unwrap multimodal wrapper: qwen3_5 -> text_config (qwen3_5_text),
	// lfm3_vl -> text_config (lfm3). The wrapper's own settings stay on raw
	// so they reach ModelConfig.
	if raw.TextConfig != nil {
		var text hfConfig
		if err := json.Unmarshal(*raw.TextConfig, &text); err != nil {
			return ModelConfig{}, fmt.Errorf("parse text_config: %w", err)
		}
		text.Quantization = raw.Quantization // outer wrapper may carry it
		text.TieWordEmbeddings = raw.TieWordEmbeddings
		if len(text.EOSTokenID) == 0 {
			text.EOSTokenID = raw.EOSTokenID
		}
		text.VisionConfig = raw.VisionConfig
		if text.ModelType == "" {
			text.ModelType = raw.ModelType
		}
		if raw.ModelType == "lfm3_vl" {
			text.ImageTokenID = raw.ImageTokenID
			text.VisionStartTokenID = raw.VisionStartTokenID
			text.VisionEndTokenID = raw.VisionEndTokenID
			text.ProjectorHiddenSize = raw.ProjectorHiddenSize
			text.ProjectorBias = raw.ProjectorBias
			text.ProjectorHiddenAct = raw.ProjectorHiddenAct
			text.ProjectorLNEps = raw.ProjectorLNEps
		}
		raw = text
	}

	cfg := ModelConfig{
		Arch:              raw.ModelType,
		VocabSize:         raw.VocabSize,
		HiddenSize:        raw.HiddenSize,
		IntermediateSize:  raw.IntermediateSize,
		NumLayers:         raw.NumHiddenLayers,
		NumHeads:          raw.NumAttentionHeads,
		NumKVHeads:        raw.NumKVHeads,
		HeadDim:           raw.HeadDim,
		RMSNormEPS:        float32(raw.RMSNormEPS),
		RopeTheta:         raw.RopeTheta,
		BOSTokenID:        raw.BOSTokenID,
		EOSTokenID:        eosTokenID(raw.EOSTokenID),
		UseAttentionBias:  raw.AttentionBias,
		UseTiedEmbeddings: raw.TieWordEmbeddings,
		MaxPosition:       raw.MaxPositionEmbeds,

		FullAttentionInterval: raw.FullAttentionInterval,
		LinearNumKeyHeads:     raw.LinearNumKeyHeads,
		LinearNumValueHeads:   raw.LinearNumValueHeads,
		LinearKeyHeadDim:      raw.LinearKeyHeadDim,
		LinearValueHeadDim:    raw.LinearValueHeadDim,
		LinearConvKernelDim:   raw.LinearConvKernelDim,
		AttnOutputGate:        raw.AttnOutputGate,
		MTPNumHiddenLayers:    raw.MTPNumHiddenLayers,
		MTPUseDedicatedEmbeds: raw.MTPUseDedicatedEmbeds,
		NumExperts:            raw.NumExperts,
		NumExpertsPerTok:      raw.NumExpertsPerTok,
		MoEIntermediateSize:   raw.MoEIntermediateSize,
		SharedExpertInterSize: raw.SharedExpertInterSize,
		NormTopkProb:          raw.NormTopkProb,
		LayerTypes:            raw.LayerTypes,

		// Gemma4 fields
		GlobalHeadDim:           raw.GlobalHeadDim,
		NumGlobalKVHeads:        raw.NumGlobalKVHeads,
		SlidingWindow:           raw.SlidingWindow,
		SlidingWindowPattern:    raw.SlidingWindowPattern,
		NumKVSharedLayers:       raw.NumKVSharedLayers,
		HiddenSizePerLayerInput: raw.HiddenSizePerLayerInput,
		VocabSizePerLayerInput:  raw.VocabSizePerLayerInput,
		FinalLogitSoftcap:       raw.FinalLogitSoftcapping,
		UseDoubleWideMLP:        raw.UseDoubleWideMLP,
		AttentionKEqV:           raw.AttentionKEqV,
		RopeTraditional:         raw.RopeTraditional,

		// LFM3 fields
		ConvLCache:          raw.ConvLCache,
		ConvBias:            raw.ConvBias,
		UseSandwichNorm:     raw.UseSandwichNorm,
		UseAttentionGate:    raw.UseAttentionGate,
		ImageTokenID:        raw.ImageTokenID,
		VisionStartTokenID:  raw.VisionStartTokenID,
		VisionEndTokenID:    raw.VisionEndTokenID,
		ProjectorHiddenSize: raw.ProjectorHiddenSize,
		ProjectorBias:       raw.ProjectorBias,
		ProjectorHiddenAct:  raw.ProjectorHiddenAct,
		ProjectorLNEps:      float32(raw.ProjectorLNEps),
	}

	// eos_token_id may list several terminators (Qwen4: <|im_end|> and
	// <|endoftext|>). One becomes EOSTokenID; the rest still end
	// generation through StopTokenIDs.
	for _, id := range eosTokenIDs(raw.EOSTokenID) {
		if id != cfg.EOSTokenID {
			cfg.StopTokenIDs = append(cfg.StopTokenIDs, id)
		}
	}

	// mRoPE parameters from the rope_parameters section. LFM3 keys the
	// section by layer type instead, each type carrying its own theta and
	// partial-rotary factor; the full-attention entry is the default theta.
	if len(raw.RopeParameters) > 0 {
		var flat ropeParams
		if err := json.Unmarshal(raw.RopeParameters, &flat); err == nil && len(flat.RopeType) > 0 {
			if flat.PartialRotaryFactor > 0 {
				cfg.PartialRotaryFactor = flat.PartialRotaryFactor
			}
			if flat.RopeTheta > 0 {
				cfg.RopeTheta = flat.RopeTheta
			}
			cfg.MRopeSection = flat.MRopeSection
			cfg.MRopeInterleaved = flat.MRopeInterleaved
		} else {
			var byType map[string]ropeParams
			if err := json.Unmarshal(raw.RopeParameters, &byType); err != nil {
				return ModelConfig{}, fmt.Errorf("parse rope_parameters: %w", err)
			}
			cfg.RopeParamsByType = make(map[string]RopeParams, len(byType))
			for k, v := range byType {
				cfg.RopeParamsByType[k] = RopeParams{PartialRotaryFactor: v.PartialRotaryFactor, RopeTheta: v.RopeTheta, RopeType: v.RopeType}
			}
			if full, ok := byType["full_attention"]; ok {
				if full.RopeTheta > 0 {
					cfg.RopeTheta = full.RopeTheta
				}
				if full.PartialRotaryFactor > 0 {
					cfg.PartialRotaryFactor = full.PartialRotaryFactor
				}
			}
		}
	}

	// Quantization section from a pre-quantized model (mlx-community style).
	if raw.Quantization != nil {
		cfg.Quantization = &QuantConfig{
			GroupSize: raw.Quantization.GroupSize,
			Bits:      raw.Quantization.Bits,
			Mode:      raw.Quantization.Mode,
		}
		if cfg.Quantization.Mode == "" {
			cfg.Quantization.Mode = "affine"
		}
		if cfg.Quantization.GroupSize == 0 {
			cfg.Quantization.GroupSize = 64
		}
	}

	// Architecture-specific inference
	switch raw.ModelType {
	case "qwen3":
		cfg.UseQKNorm = true
		cfg.WeightPrefix = "model."
	case "qwen3_5_text":
		cfg.UseQKNorm = true
		cfg.WeightPrefix = "model.language_model."
	case "qwen3_5_moe_text":
		cfg.UseQKNorm = true
		cfg.WeightPrefix = "model.language_model."
	case "gemma4_text":
		cfg.WeightPrefix = "language_model.model."
		// Gemma's canonical chat template emits {{ bos_token }} before the
		// first turn, and raw completions without it degrade to noise —
		// verified on the 12B sprout-tuned build (garbage without BOS,
		// clean "**Paris**" with it). Default to <bos>=2 when the config
		// doesn't carry one.
		if cfg.BOSTokenID == 0 {
			cfg.BOSTokenID = 2
		}
		cfg.StopTokenIDs = []int{106} // <turn|> — end of turn marker
		if cfg.GlobalHeadDim == 0 {
			cfg.GlobalHeadDim = cfg.HeadDim
		}
		if len(cfg.LayerTypes) > 0 {
			// Derive the positional pattern from the explicit layer_types so
			// isFullAttention(i, pattern) matches the config's per-layer
			// assignments (these models use a 6-pattern: full at 5, 11, ...).
			cfg.SlidingWindowPattern = 0
			for i, t := range cfg.LayerTypes {
				if t == "full_attention" {
					cfg.SlidingWindowPattern = i + 1
					break
				}
			}
		}
		if cfg.SlidingWindowPattern == 0 {
			cfg.SlidingWindowPattern = 5
		}
		// Generate layer_types if not present in config
		if len(cfg.LayerTypes) == 0 && cfg.NumLayers > 0 {
			cfg.LayerTypes = make([]string, cfg.NumLayers)
			for i := range cfg.LayerTypes {
				if (i+1)%cfg.SlidingWindowPattern == 0 {
					cfg.LayerTypes[i] = "full_attention"
				} else {
					cfg.LayerTypes[i] = "sliding_attention"
				}
			}
		}
	case "gemma4_unified_text":
		// Gemma4 "unified" checkpoints (12B dense, 26B/31B MoE): same text
		// block as gemma4_text with a wider full-attention config — global
		// head dim 2x, attention_k_eq_v on full layers with a single global
		// KV head. Raw-HF layout prefixes tensors "model.language_model.";
		// the loader probes both prefixes.
		cfg.Arch = "gemma4_text"
		cfg.WeightPrefix = ""
		if cfg.BOSTokenID == 0 {
			cfg.BOSTokenID = 2
		}
		cfg.StopTokenIDs = []int{106}
		if cfg.GlobalHeadDim == 0 {
			cfg.GlobalHeadDim = cfg.HeadDim
		}
		if len(cfg.LayerTypes) > 0 {
			cfg.SlidingWindowPattern = 0
			for i, t := range cfg.LayerTypes {
				if t == "full_attention" {
					cfg.SlidingWindowPattern = i + 1
					break
				}
			}
		}
		if cfg.SlidingWindowPattern == 0 {
			cfg.SlidingWindowPattern = 5
		}
		if len(cfg.LayerTypes) == 0 && cfg.NumLayers > 0 {
			cfg.LayerTypes = make([]string, cfg.NumLayers)
			for i := range cfg.LayerTypes {
				if (i+1)%cfg.SlidingWindowPattern == 0 {
					cfg.LayerTypes[i] = "full_attention"
				} else {
					cfg.LayerTypes[i] = "sliding_attention"
				}
			}
		}
	case "inkling2_loop", "inkling2_loop_text":
		// The loop, message and block-residual settings live in text_config
		// and are read by the architecture itself; only the shared decoder
		// fields are mapped here.
		cfg.Arch = "inkling2_loop_text"
		cfg.WeightPrefix = "model.language_model."
	case "lfm2":
		cfg.WeightPrefix = "model."
		// Liquid's config dialect declares the conv/attention mix via
		// full_attn_idxs (indices of full-attention layers); everything else
		// is a short-conv layer. Translate to layer_types for New().
		if len(cfg.LayerTypes) == 0 && len(raw.FullAttnIdxs) > 0 && cfg.NumLayers > 0 {
			cfg.LayerTypes = make([]string, cfg.NumLayers)
			for i := range cfg.LayerTypes {
				cfg.LayerTypes[i] = "sliding_attention" // conv layer, in lfm2 terms
			}
			for _, idx := range raw.FullAttnIdxs {
				if idx >= 0 && idx < cfg.NumLayers {
					cfg.LayerTypes[idx] = "full_attention"
				}
			}
		}
	case "lfm3":
		// Both checkpoint layouts are probed at load time (see lfm3.New's
		// DetectWeightPrefix): the MLX conversion of the VL model prefixes
		// the text model "language_model.model.", a text-only one "model.".
		cfg.WeightPrefix = "language_model.model."
		if cfg.ConvLCache == 0 {
			cfg.ConvLCache = 7
		}
		// The config omits use_attention_gate and the reference defaults it
		// on; the loader drops the gate when the checkpoint has no
		// gate_proj tensors.
		cfg.UseAttentionGate = true
		cfg.VisionConfig = raw.VisionConfig
	default:
		cfg.WeightPrefix = "model."
	}

	// Defaults for optional fields
	if cfg.HeadDim == 0 {
		cfg.HeadDim = cfg.HiddenSize / cfg.NumHeads
	}
	if cfg.NumKVHeads == 0 {
		cfg.NumKVHeads = cfg.NumHeads // MHA fallback
	}
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = 10000.0
	}
	if cfg.RMSNormEPS == 0 {
		if raw.NormEPS != 0 {
			cfg.RMSNormEPS = float32(raw.NormEPS)
		} else {
			cfg.RMSNormEPS = 1e-6
		}
	}
	if cfg.PartialRotaryFactor == 0 {
		cfg.PartialRotaryFactor = 1.0 // full rotation (qwen3-style)
	}
	if cfg.FullAttentionInterval == 0 {
		cfg.FullAttentionInterval = 1 // all layers full attention
	}
	if cfg.LinearConvKernelDim == 0 {
		cfg.LinearConvKernelDim = 4
	}

	return cfg, nil
}

func (c ModelConfig) String() string {
	kind := "full-attn"
	if c.HybridLinearAttn() {
		kind = fmt.Sprintf("hybrid(%d:1)", c.FullAttentionInterval)
	}
	return fmt.Sprintf("%s(%s, hidden=%d, layers=%d, heads=%d, kv_heads=%d, head_dim=%d, vocab=%d)",
		c.Arch, kind, c.HiddenSize, c.NumLayers, c.NumHeads, c.NumKVHeads, c.HeadDim, c.VocabSize)
}

// freeArr releases a tensor array if non-nil (nil-safe, matching Array.Free).
func freeArr(a tensor.Array) {
	if a != nil {
		a.Free()
	}
}

// eosTokenID picks the terminator generation stops on. A list may name
// several (MiniCPM5: [</s>, <|im_end|>]; Qwen4: [<|im_end|>, <|endoftext|>])
// and the chat terminator is the one generation actually hits, so prefer the
// largest id; Model load still prefers the tokenizer's EOS when it has one.
func eosTokenID(raw json.RawMessage) int {
	best := 0
	for _, id := range eosTokenIDs(raw) {
		if id > best {
			best = id
		}
	}
	return best
}

// eosTokenIDs lists every terminator an eos_token_id names, in file order;
// an absent or malformed field yields none.
func eosTokenIDs(raw json.RawMessage) []int {
	var one int
	if json.Unmarshal(raw, &one) == nil {
		return []int{one}
	}
	var many []int
	if json.Unmarshal(raw, &many) == nil {
		return many
	}
	return nil
}
