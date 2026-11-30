//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

// Package lfm3 implements Liquid AI's LFM3 text decoder and the LFM3-VL
// vision-language checkpoint that wraps it.
//
// LFM3 is a tri-hybrid: most layers are gated short convolutions
// (depthwise Conv1d, kernel 7), the rest are grouped-query attention split
// between sliding-window (window 256, theta 10k) and global (theta 1M,
// half the head dim rotated, the other half left unrotated). Every layer
// uses sandwich norm (an RMSNorm after the block output as well as before
// its input) and attention layers gate each head's output with a sigmoid
// projected from the block input.
package lfm3

import (
	"fmt"
	"math"
	"path/filepath"
	"runtime"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

func init() {
	llm.RegisterArchitecture("lfm3", New)
}

// Model is the LFM3 architecture. A text-only checkpoint has no vision
// tower; a VL checkpoint (model_type lfm3_vl) does and implements
// llm.MultimodalArchitecture.
type Model struct {
	cfg         llm.ModelConfig
	backend     tensor.Backend
	stream      tensor.Stream
	w           *weights
	vision      *visionTower
	visionMerge int
	ropeFull    tensor.Array // per-type rotary tables, [headDim/2] periods
	ropeSlide   tensor.Array

	// imgFeatures/imgSpans carry one image prompt's encoded features into
	// the embedding lookup during ForwardPrefillImages.
	imgFeatures tensor.Array
	imgSpans    []llm.ImageInput

	// cd is the compiled decode closure state; nil unless a generation is
	// between PrepareCompiledDecode and ReleaseCompiledDecode.
	cd *compiledDecode
}

// CacheSlots is the number of KV/state slots the model needs: one per layer.
func (m *Model) CacheSlots() int { return m.cfg.NumLayers }

func New(cfg llm.ModelConfig, backend tensor.Backend) (llm.Architecture, error) {
	if cfg.NumLayers == 0 || len(cfg.LayerTypes) != cfg.NumLayers {
		return nil, fmt.Errorf("lfm3: config needs layer_types for all %d layers, got %d", cfg.NumLayers, len(cfg.LayerTypes))
	}
	if cfg.ConvLCache < 2 {
		return nil, fmt.Errorf("lfm3: conv_L_cache %d is too small", cfg.ConvLCache)
	}
	return &Model{cfg: cfg, backend: backend, visionMerge: 2}, nil
}

func (m *Model) Config() llm.ModelConfig   { return m.cfg }
func (m *Model) SetStream(s tensor.Stream) { m.stream = s }

// visionConfig is the vision_config section of an LFM3-VL checkpoint.
type visionConfig struct {
	HiddenSize        int      `json:"hidden_size"`
	IntermediateSize  int      `json:"intermediate_size"`
	NumHiddenLayers   int      `json:"num_hidden_layers"`
	NumAttentionHeads int      `json:"num_attention_heads"`
	NumKeyValueHeads  int      `json:"num_key_value_heads"`
	PatchSize         int      `json:"patch_size"`
	TemporalPatchSize int      `json:"temporal_patch_size"`
	SpatialMergeSize  int      `json:"spatial_merge_size"`
	InChannels        int      `json:"in_channels"`
	ConvKernelSize    int      `json:"conv_kernel_size"`
	NormEPS           float64  `json:"norm_eps"`
	LayerTypes        []string `json:"layer_types"`
	RopeParameters    struct {
		RopeTheta float64 `json:"rope_theta"`
	} `json:"rope_parameters"`
}

type weights struct {
	embed         *llm.Embedding
	embeddingNorm tensor.Array
	layers        []layerWeights
}

type layerWeights struct {
	operatorNorm     tensor.Array
	postOperatorNorm tensor.Array
	ffnNorm          tensor.Array
	postFfnNorm      tensor.Array

	// conv layers
	convWeight tensor.Array // [hidden, kernel, 1], depthwise
	inProj     *llm.Linear  // [3*hidden, hidden]
	outProj    *llm.Linear  // [hidden, hidden]

	// attention layers
	qProj    *llm.Linear
	kProj    *llm.Linear
	vProj    *llm.Linear
	oProj    *llm.Linear
	gateProj *llm.Linear // [numHeads, hidden], nil when the checkpoint has none
	qNorm    tensor.Array
	kNorm    tensor.Array

	w1, w3, w2 *llm.Linear
}

func (m *Model) InitWeights(path string, s tensor.Stream) error {
	sf, err := llm.OpenSafetensors(path)
	if err != nil {
		return err
	}
	defer sf.Release()

	prefix := sf.DetectWeightPrefix([]string{m.cfg.WeightPrefix, "language_model.model.", "model."})
	if prefix == "" {
		return fmt.Errorf("lfm3: no text model weights under %q", m.cfg.WeightPrefix)
	}
	m.cfg.WeightPrefix = prefix

	// Merge-at-load adapter (nil when the model dir has no lora_*.safetensors).
	// The merge happens inside this function, so the file is released before
	// returning; the merged weights own nothing from it.
	lora, err := llm.LoadLoraAdapter(filepath.Dir(path))
	if err != nil {
		return fmt.Errorf("load lora adapter: %w", err)
	}
	if lora != nil {
		defer lora.File.Release()
	}

	w := &weights{layers: make([]layerWeights, m.cfg.NumLayers)}
	quant := m.cfg.Quantization

	w.embed, err = llm.LoadEmbedding(sf, prefix+"embed_tokens.weight", m.backend, s, quant)
	if err != nil {
		return fmt.Errorf("load embed_tokens: %w", err)
	}
	w.embeddingNorm, err = sf.Get(prefix+"embedding_norm.weight", m.backend, s)
	if err != nil {
		return fmt.Errorf("load embedding_norm: %w", err)
	}

	for i := 0; i < m.cfg.NumLayers; i++ {
		p := fmt.Sprintf("%slayers.%d", prefix, i)
		lw := &w.layers[i]
		get := func(name string) (tensor.Array, error) { return sf.Get(p+name, m.backend, s) }
		lin := func(name string) (*llm.Linear, error) {
			return llm.LoadLinearLora(sf, p+name, m.backend, s, quant, lora)
		}

		if lw.operatorNorm, err = get(".operator_norm.weight"); err != nil {
			return fmt.Errorf("layer %d operator_norm: %w", i, err)
		}
		if lw.ffnNorm, err = get(".ffn_norm.weight"); err != nil {
			return fmt.Errorf("layer %d ffn_norm: %w", i, err)
		}
		if m.cfg.UseSandwichNorm {
			if lw.postOperatorNorm, err = get(".post_operator_norm.weight"); err != nil {
				return fmt.Errorf("layer %d post_operator_norm: %w", i, err)
			}
			if lw.postFfnNorm, err = get(".post_ffn_norm.weight"); err != nil {
				return fmt.Errorf("layer %d post_ffn_norm: %w", i, err)
			}
		}
		if lw.w1, err = lin(".feed_forward.w1.weight"); err != nil {
			return fmt.Errorf("layer %d ff w1: %w", i, err)
		}
		if lw.w3, err = lin(".feed_forward.w3.weight"); err != nil {
			return fmt.Errorf("layer %d ff w3: %w", i, err)
		}
		if lw.w2, err = lin(".feed_forward.w2.weight"); err != nil {
			return fmt.Errorf("layer %d ff w2: %w", i, err)
		}

		if m.cfg.LayerTypes[i] == "conv" {
			// The checkpoint stores the depthwise kernel in MLX's
			// [C_out, kernel, 1] layout already.
			if lw.convWeight, err = get(".conv.conv.weight"); err != nil {
				return fmt.Errorf("layer %d conv weight: %w", i, err)
			}
			if lw.inProj, err = lin(".conv.in_proj.weight"); err != nil {
				return fmt.Errorf("layer %d conv in_proj: %w", i, err)
			}
			if lw.outProj, err = lin(".conv.out_proj.weight"); err != nil {
				return fmt.Errorf("layer %d conv out_proj: %w", i, err)
			}
			continue
		}

		if lw.qProj, err = lin(".self_attn.q_proj.weight"); err != nil {
			return fmt.Errorf("layer %d q_proj: %w", i, err)
		}
		if lw.kProj, err = lin(".self_attn.k_proj.weight"); err != nil {
			return fmt.Errorf("layer %d k_proj: %w", i, err)
		}
		if lw.vProj, err = lin(".self_attn.v_proj.weight"); err != nil {
			return fmt.Errorf("layer %d v_proj: %w", i, err)
		}
		if lw.oProj, err = lin(".self_attn.o_proj.weight"); err != nil {
			return fmt.Errorf("layer %d o_proj: %w", i, err)
		}
		if lw.qNorm, err = get(".self_attn.q_norm.weight"); err != nil {
			return fmt.Errorf("layer %d q_norm: %w", i, err)
		}
		if lw.kNorm, err = get(".self_attn.k_norm.weight"); err != nil {
			return fmt.Errorf("layer %d k_norm: %w", i, err)
		}
		if sf.Has(p + ".self_attn.gate_proj.weight") {
			if lw.gateProj, err = lin(".self_attn.gate_proj.weight"); err != nil {
				return fmt.Errorf("layer %d gate_proj: %w", i, err)
			}
		}
	}

	if err := m.loadRotary(s); err != nil {
		return err
	}
	m.w = w

	if m.cfg.VisionConfig != nil {
		if err := m.loadVision(sf, s); err != nil {
			return err
		}
	}

	sf.Release()
	runtime.GC()
	return nil
}

// loadRotary builds the per-layer-type rotary tables. MLX's fast_rope takes
// the rotation period per frequency pair (1/inv_freq), pairing dim j with
// dim j+headDim/2. Full-attention layers rotate only the first
// partialRotaryFactor of the head: the remaining pairs get an infinite
// period, which leaves them unrotated.
func (m *Model) loadRotary(s tensor.Stream) (err error) {
	m.ropeFull, err = m.ropeTable(m.cfg.RopeTheta, m.cfg.PartialRotaryFactor, s)
	if err != nil {
		return err
	}
	slide := m.cfg.RopeParamsByType["sliding_attention"]
	theta := slide.RopeTheta
	if theta == 0 {
		theta = m.cfg.RopeTheta
	}
	factor := slide.PartialRotaryFactor
	if factor == 0 {
		factor = 1
	}
	m.ropeSlide, err = m.ropeTable(theta, factor, s)
	return err
}

func (m *Model) ropeTable(theta float64, partial float32, s tensor.Stream) (tensor.Array, error) {
	hd := m.cfg.HeadDim
	periods := make([]float32, hd/2)
	rotated := int(float32(hd)*partial) / 2
	for i := range periods {
		if i < rotated {
			periods[i] = float32(math.Pow(theta, float64(2*i)/float64(hd)))
		} else {
			periods[i] = float32(math.Inf(1))
		}
	}
	return m.backend.NewArrayFromFloat32(periods, []int{hd / 2})
}

func (m *Model) FreeWeights() {
	m.ReleaseCompiledDecode()
	if m.w == nil {
		return
	}
	m.w.embed.Free()
	freeArr(m.w.embeddingNorm)
	for i := range m.w.layers {
		lw := &m.w.layers[i]
		freeArr(lw.operatorNorm)
		freeArr(lw.postOperatorNorm)
		freeArr(lw.ffnNorm)
		freeArr(lw.postFfnNorm)
		freeArr(lw.convWeight)
		freeArr(lw.qNorm)
		freeArr(lw.kNorm)
		for _, l := range []*llm.Linear{lw.inProj, lw.outProj, lw.qProj, lw.kProj, lw.vProj, lw.oProj, lw.gateProj, lw.w1, lw.w3, lw.w2} {
			if l != nil {
				l.Free()
			}
		}
	}
	m.w = nil
	freeArr(m.ropeFull)
	freeArr(m.ropeSlide)
	m.ropeFull, m.ropeSlide = nil, nil
	if m.vision != nil {
		m.vision.free()
		m.vision = nil
	}
}

func (m *Model) rmsNorm(x, weight tensor.Array) (tensor.Array, error) {
	return llm.RMSNorm(x, weight, m.cfg.RMSNormEPS, m.backend, m.stream)
}

func freeArr(a tensor.Array) {
	if a != nil {
		a.Free()
	}
}
