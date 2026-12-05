//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// loader reads one checkpoint's tensors. fold is set for raw HF exports,
// which store the additive norm weights as w for a 1+w scale; mlx-lm
// conversions ship them already folded.
type loader struct {
	sf     *llm.SafetensorsFile
	b      tensor.Backend
	s      tensor.Stream
	quant  *llm.QuantConfig
	fold   bool
	prefix string
}

func (ld *loader) linear(name string) (*llm.Linear, error) {
	return llm.LoadLinear(ld.sf, name+".weight", ld.b, ld.s, ld.quant)
}

// norm reads an additive norm weight (stored as w, used as 1+w).
func (ld *loader) norm(name string) (tensor.Array, error) {
	wt, err := ld.sf.Get(name+".weight", ld.b, ld.s)
	if err != nil {
		return nil, err
	}
	if !ld.fold {
		return wt, nil
	}
	one, err := ld.b.NewArrayFromFloat32([]float32{1}, []int{1})
	if err != nil {
		wt.Free()
		return nil, err
	}
	defer one.Free()
	oneCast, err := ld.b.AsType(one, wt.Dtype(), ld.s)
	if err != nil {
		wt.Free()
		return nil, err
	}
	defer oneCast.Free()
	folded, err := ld.b.Add(wt, oneCast, ld.s)
	wt.Free()
	return folded, err
}

// plain reads the tensor `<name>.weight` as stored.
func (ld *loader) plain(name string) (tensor.Array, error) {
	return ld.tensor(name + ".weight")
}

// tensor reads one exact checkpoint key as stored.
func (ld *loader) tensor(key string) (tensor.Array, error) {
	return ld.sf.Get(key, ld.b, ld.s)
}

func init() {
	llm.RegisterArchitecture("qwen4_moe_text", New)
}

// Model is the Qwen4 text decoder: Gated DeltaNet and gated attention
// layers over hyper-connections, with MoE MLPs.
type Model struct {
	cfg    *Config
	engCfg llm.ModelConfig
	b      tensor.Backend
	s      tensor.Stream
	w      *weights
	// pleSlots maps a PLE layer to the extra cache slot holding its
	// n-gram context and short-conv rows.
	pleSlots map[int]int

	// lastHidden is the [1,1,hc*d] hyper state at the last processed
	// position, before the mixer: all an exact prompt-cache hit needs.
	lastHidden tensor.Array

	// vision is nil for a text-only checkpoint.
	vision *visionTower
	// visionCfg is non-nil when the checkpoint declares a vision_config,
	// whether or not its weights are present.
	visionCfg    *VisionConfig
	imageTokenID int

	// imgFeatures holds the tower's output for the images of the prefill in
	// progress, [1, totalImageTokens, d] in prompt order; imgSpans are their
	// token spans. Both are set only for the duration of that prefill.
	imgFeatures tensor.Array
	imgSpans    []llm.ImageInput
	// mropeCos/mropeSin hold per-token rotary tables for a prefill with
	// images, whose positions are 3-D.
	mropeCos, mropeSin tensor.Array
	mrope              *llm.MRoPE
	// posDelta shifts decode positions after a prompt containing images.
	posDelta int

	// cd is the compiled decode closure and its state, nil until
	// PrepareCompiledDecode runs.
	cd *compiledDecode
}

type decoderLayer struct {
	linearAttn *gatedDeltaNet
	selfAttn   *fullAttention
	ple        *pleLayer
	moe        *sparseMoeBlock
	attnHC     *gatedResidual
	mlpHC      *gatedResidual
}

type weights struct {
	embed  *llm.Embedding
	lmHead *llm.Embedding // nil when tied
	layers []decoderLayer
	mixer  *gatedResidual
}

// New builds the architecture. The hyper-connection and PLE settings are not
// on llm.ModelConfig, so the decoder re-reads config.json from cfg.ModelDir.
func New(cfg llm.ModelConfig, b tensor.Backend) (llm.Architecture, error) {
	if cfg.ModelDir == "" {
		return nil, fmt.Errorf("qwen4: ModelDir is required")
	}
	path := cfg.ModelDir + "/config.json"
	own, err := LoadConfig(path)
	if err != nil {
		return nil, err
	}
	m := newModel(own, cfg, b)
	vc, err := loadVisionConfig(path)
	if err != nil {
		return nil, err
	}
	m.visionCfg = vc
	m.imageTokenID = loadImageTokenID(path)
	return m, nil
}

func newModel(own *Config, cfg llm.ModelConfig, b tensor.Backend) *Model {
	m := &Model{cfg: own, engCfg: cfg, b: b, pleSlots: map[int]int{}}
	slot := own.NumHiddenLayers
	for i := 0; i < own.NumHiddenLayers; i++ {
		if own.hasPLE(i) {
			m.pleSlots[i] = slot
			slot++
		}
	}
	return m
}

// CacheSlots is one per layer, plus one per PLE layer.
func (m *Model) CacheSlots() int { return m.cfg.NumHiddenLayers + len(m.pleSlots) }

func (m *Model) Config() llm.ModelConfig { return m.engCfg }

func (m *Model) SetStream(s tensor.Stream) { m.s = s }

// InitWeights loads the checkpoint at path (a safetensors file or a sharded
// index).
func (m *Model) InitWeights(path string, s tensor.Stream) error {
	if m.s == nil {
		m.SetStream(s)
	}
	sf, err := llm.OpenSafetensors(path)
	if err != nil {
		return err
	}
	defer sf.Release()

	prefix := sf.DetectWeightPrefix([]string{"model.", "model.language_model."})
	if prefix == "" {
		return fmt.Errorf("qwen4: no recognized weight prefix in %s", path)
	}
	ld := &loader{sf: sf, b: m.b, s: m.s, quant: m.engCfg.Quantization, fold: prefix != "model.", prefix: prefix}
	if m.visionCfg != nil && sf.Has(prefix+"vision_tower.pos_embed.weight") {
		vision, err := loadVisionTower(ld, m.visionCfg)
		if err != nil {
			return fmt.Errorf("load vision_tower: %w", err)
		}
		m.vision = vision
	}

	w := &weights{layers: make([]decoderLayer, m.cfg.NumHiddenLayers)}
	if w.embed, err = llm.LoadEmbedding(sf, prefix+"embed_tokens.weight", m.b, m.s, ld.quant); err != nil {
		return fmt.Errorf("load embed_tokens: %w", err)
	}
	if !m.cfg.TieWordEmbeddings {
		lmPrefix := "lm_head"
		if !sf.Has(lmPrefix + ".weight") {
			lmPrefix = prefix + "lm_head"
		}
		if w.lmHead, err = llm.LoadEmbedding(sf, lmPrefix+".weight", m.b, m.s, ld.quant); err != nil {
			return fmt.Errorf("load lm_head: %w", err)
		}
	}

	for i := range w.layers {
		p := fmt.Sprintf("%slayers.%d", prefix, i)
		l := &w.layers[i]
		if m.cfg.isLinear(i) {
			l.linearAttn = newGatedDeltaNet(m.cfg)
			if err := l.linearAttn.loadWeights(ld, p+".linear_attn"); err != nil {
				return fmt.Errorf("layer %d linear_attn: %w", i, err)
			}
		} else {
			l.selfAttn = newFullAttention(m.cfg)
			if err := l.selfAttn.loadWeights(ld, p+".self_attn"); err != nil {
				return fmt.Errorf("layer %d self_attn: %w", i, err)
			}
		}
		if slot, ok := m.pleSlots[i]; ok {
			l.ple = newPLELayer(m.cfg, pleOrder(m.cfg, i), slot)
			if err := l.ple.loadWeights(ld, p+".ple"); err != nil {
				return fmt.Errorf("layer %d ple: %w", i, err)
			}
		}
		l.moe = &sparseMoeBlock{numExpertsPerTok: m.cfg.NumExpertsPerTok}
		if err := l.moe.loadWeights(ld, p); err != nil {
			return fmt.Errorf("layer %d moe: %w", i, err)
		}
		l.attnHC = newGatedResidual(m.cfg, true)
		if err := l.attnHC.loadWeights(ld, p+".attn_hyper_connection"); err != nil {
			return fmt.Errorf("layer %d attn_hyper_connection: %w", i, err)
		}
		l.mlpHC = newGatedResidual(m.cfg, true)
		if err := l.mlpHC.loadWeights(ld, p+".mlp_hyper_connection"); err != nil {
			return fmt.Errorf("layer %d mlp_hyper_connection: %w", i, err)
		}
	}
	w.mixer = newGatedResidual(m.cfg, false)
	if err := w.mixer.loadWeights(ld, prefix+"hyper_connection_mixer"); err != nil {
		return fmt.Errorf("hyper_connection_mixer: %w", err)
	}
	m.w = w
	return nil
}

func (m *Model) FreeWeights() {
	m.vision.free()
	m.vision = nil
	freeArr(m.lastHidden)
	m.lastHidden = nil
	if m.w == nil {
		return
	}
	m.w.free()
	m.w = nil
}

func (w *weights) free() {
	w.embed.Free()
	if w.lmHead != nil {
		w.lmHead.Free()
	}
	for i := range w.layers {
		l := &w.layers[i]
		if l.linearAttn != nil {
			l.linearAttn.free()
		}
		if l.selfAttn != nil {
			l.selfAttn.free()
		}
		if l.ple != nil {
			l.ple.free()
		}
		if l.moe != nil {
			l.moe.free()
		}
		l.attnHC.free()
		l.mlpHC.free()
	}
	w.mixer.free()
}

// pleOrder is the index of layer i in the config's ple_layer_ids.
func pleOrder(cfg *Config, i int) int {
	for k, id := range cfg.PLELayerIDs {
		if id == i+1 {
			return k
		}
	}
	return 0
}
