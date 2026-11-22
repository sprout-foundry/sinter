//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

// Package inkling2 implements Thinking Machines' Inkling 2 Mini: a looped
// mixture-of-experts decoder.
//
// The decoder has 24 physical layers but executes 48 layer visits per token.
// Layers 0..5 run once, layers 6..17 (the "core") run numPasses times, and
// layers 18..23 run once. Every core pass starts from the same pre-loop
// hidden state; passes after the first read messages from the previous pass
// through rank-64 gates into the q, k, v and MLP inputs.
//
// Layers do not simply accumulate into one residual stream. Every
// n_layers_per_attn_res_block-th layer is a block boundary: its attention
// output starts a new block snapshot instead of being added to the running
// residual, and later layers attend over the snapshots collected so far
// with learned queries. That is what "block attention residual" refers to.
package inkling2

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

func init() {
	llm.RegisterArchitecture("inkling2_loop_text", New)
}

// Model is the Inkling 2 Mini text decoder.
type Model struct {
	cfg     *Config
	b       tensor.Backend
	s       tensor.Stream
	o       ops
	w       *weights
	logitsW *llm.Embedding // lm_head, untied from embed_tokens

	// dtype is the model's compute dtype; the residual stream is carried in
	// it between layers.
	dtype tensor.Dtype
}

// New builds the architecture from the engine's model config. Inkling's
// loop, message and block-residual settings do not fit llm.ModelConfig, so
// the architecture re-reads its own config.json from cfg.ModelDir.
func New(cfg llm.ModelConfig, b tensor.Backend) (llm.Architecture, error) {
	if cfg.ModelDir == "" {
		return nil, fmt.Errorf("inkling2: ModelDir is required")
	}
	if !b.NativeQuantization() {
		// The routed experts are NVFP4/MXFP8, which only the MLX backend can
		// dequantize inside gather_qmm.
		return nil, fmt.Errorf("inkling2: %s backend cannot run NVFP4 experts", b.Name())
	}
	s, err := b.DefaultGPUStream()
	if err != nil {
		return nil, fmt.Errorf("inkling2: stream: %w", err)
	}
	return Load(cfg.ModelDir, b, s)
}

// Load reads an Inkling 2 Mini checkpoint directory.
func Load(dir string, b tensor.Backend, s tensor.Stream) (*Model, error) {
	cfg, err := LoadConfig(dir + "/config.json")
	if err != nil {
		return nil, err
	}
	m := &Model{cfg: cfg, b: b, s: s, o: ops{b: b, s: s}, dtype: tensor.BFloat16}
	if cfg.TorchDType == "float16" {
		m.dtype = tensor.Float16
	} else if cfg.TorchDType == "float32" {
		m.dtype = tensor.Float32
	}
	if err := m.InitWeights(dir+"/model.safetensors", s); err != nil {
		return nil, err
	}
	return m, nil
}

// Interface methods.

func (m *Model) Config() llm.ModelConfig {
	return llm.ModelConfig{
		Arch:                m.cfg.ModelType,
		VocabSize:           m.cfg.VocabSize,
		HiddenSize:          m.cfg.HiddenSize,
		NumLayers:           m.cfg.NumHiddenLayers,
		NumHeads:            m.cfg.NumAttentionHeads,
		NumKVHeads:          m.cfg.NumKVHeads,
		HeadDim:             m.cfg.HeadDim,
		RMSNormEPS:          float32(m.cfg.RMSNormEPS),
		EOSTokenID:          m.cfg.EOSTokenID,
		NumExperts:          m.cfg.NRoutedExperts,
		NumExpertsPerTok:    m.cfg.NumExpertsPerTok,
		MoEIntermediateSize: m.cfg.IntermediateSize,
	}
}

func (m *Model) SetStream(s tensor.Stream) {
	m.s = s
	m.o.s = s
}

// ForwardPrefill runs the full prompt and returns the last position's logits.
func (m *Model) ForwardPrefill(ids tensor.Array, seqLen int, cache *llm.KVCache) ([]float32, error) {
	return m.forward(ids, seqLen, 0)
}

// ForwardPrefillFrom runs a delta sequence that extends an already-processed
// prefix. Inkling keeps no restorable KV state, so the delta is evaluated on
// its own; startPos still places it at the right absolute position so the
// relative-position bias and log scaling see the correct offsets.
func (m *Model) ForwardPrefillFrom(ids tensor.Array, seqLen, startPos int, cache *llm.KVCache) ([]float32, error) {
	return m.forward(ids, seqLen, startPos)
}

// ForwardDecode runs one token at an absolute position.
func (m *Model) ForwardDecode(tokenID int, pos int, cache *llm.KVCache) ([]float32, error) {
	ids, err := m.b.NewArrayFromInt32([]int32{int32(tokenID)}, []int{1, 1})
	if err != nil {
		return nil, fmt.Errorf("inkling2: decode ids: %w", err)
	}
	defer ids.Free()
	return m.forward(ids, 1, pos)
}

// InitWeights loads the checkpoint from dir (a directory with sharded
// safetensors and an index, or a single safetensors file).
func (m *Model) InitWeights(path string, s tensor.Stream) error {
	w, err := loadWeights(path, m.cfg, m.b, s)
	if err != nil {
		return err
	}
	m.w = w
	m.logitsW = w.lmHead
	return nil
}

func (m *Model) FreeWeights() {
	if m.w != nil {
		m.w.free()
		m.w = nil
	}
	m.o.freeScalars()
}
