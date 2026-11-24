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

	// distIdx/distMask cache the single-query relative-bias distance table,
	// which depends only on the key offset and context length.
	distIdx  []int32
	distMask []float32

	// prefillTabs holds the current forward pass's attention tables, one per
	// chunk geometry; freed when the pass ends.
	prefillTabs map[prefillKey]*prefillTab

	// cd is the compiled decode closure, live only for the duration of a
	// generation. Nil outside compiled decode.
	cd *compiledDecode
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
	// The engine loads the weights through InitWeights afterwards, on the
	// OS thread it pins for the load.
	return newModel(cfg.ModelDir, b, nil)
}

// Load reads an Inkling 2 Mini checkpoint directory.
func Load(dir string, b tensor.Backend, s tensor.Stream) (*Model, error) {
	m, err := newModel(dir, b, s)
	if err != nil {
		return nil, err
	}
	if err := m.InitWeights(dir+"/model.safetensors", s); err != nil {
		return nil, err
	}
	return m, nil
}

// newModel builds the model from its config, without weights.
func newModel(dir string, b tensor.Backend, s tensor.Stream) (*Model, error) {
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
	return m, nil
}

// Interface methods.

// CacheSlots reports one cache slot per layer visit: the pre-loop layers, the
// core layers once per pass, and the post-loop layers. Each visit keeps its
// own K/V and convolution state, so a 24-layer model with a 3-pass core over
// 12 layers needs 48 slots.
func (m *Model) CacheSlots() int {
	c := m.cfg
	return c.CoreStart + c.NumPasses*(c.CoreEnd-c.CoreStart) + (c.NumHiddenLayers - c.CoreEnd)
}

// visit is one execution of a physical layer, with the slot its cache state
// lives in.
type visit struct {
	layer int
	slot  int
}

// visits enumerates the layer execution order: pre-loop layers once, the core
// once per pass, then the post-loop layers.
func (m *Model) visits() []visit {
	c := m.cfg
	out := make([]visit, 0, m.CacheSlots())
	slot := 0
	for i := 0; i < c.CoreStart; i++ {
		out = append(out, visit{layer: i, slot: slot})
		slot++
	}
	for pass := 0; pass < c.NumPasses; pass++ {
		for i := c.CoreStart; i < c.CoreEnd; i++ {
			out = append(out, visit{layer: i, slot: slot})
			slot++
		}
	}
	for i := c.CoreEnd; i < c.NumHiddenLayers; i++ {
		out = append(out, visit{layer: i, slot: slot})
		slot++
	}
	return out
}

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
	return m.prefill(ids, seqLen, 0, cache)
}

// ForwardPrefillFrom runs a delta sequence that extends an already-processed
// prefix. The cache must hold that prefix: each visit's K/V and convolution
// state are read back, so the delta attends to the real history rather than
// starting cold. startPos places the delta at its absolute position, which
// the relative-position bias and log scaling depend on.
func (m *Model) ForwardPrefillFrom(ids tensor.Array, seqLen, startPos int, cache *llm.KVCache) ([]float32, error) {
	return m.prefill(ids, seqLen, startPos, cache)
}

// ForwardDecode runs one token at an absolute position.
func (m *Model) ForwardDecode(tokenID int, pos int, cache *llm.KVCache) ([]float32, error) {
	ids, err := m.b.NewArrayFromInt32([]int32{int32(tokenID)}, []int{1, 1})
	if err != nil {
		return nil, fmt.Errorf("inkling2: decode ids: %w", err)
	}
	defer ids.Free()
	return m.forward(ids, 1, pos, cache, true)
}

// InitWeights loads the checkpoint from dir (a directory with sharded
// safetensors and an index, or a single safetensors file).
func (m *Model) InitWeights(path string, s tensor.Stream) error {
	if m.s == nil {
		m.SetStream(s)
	}
	w, err := loadWeights(path, m.cfg, m.b, s)
	if err != nil {
		return err
	}
	if m.w != nil {
		m.w.free()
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
