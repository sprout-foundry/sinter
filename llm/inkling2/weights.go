//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// weights holds every tensor the forward pass reads. Physical layers are
// stored once; the loop reuses the core layers' weights for each pass.
type weights struct {
	embedTokens *llm.Embedding
	// lmHead is the output projection. The checkpoint never ties it to
	// embed_tokens.
	lmHead    *llm.Embedding
	embedNorm tensor.Array // [hidden]
	finalNorm tensor.Array // [hidden]

	// Block-residual attention queries. nil means "no block attention" for
	// that site.
	finalInputQuery tensor.Array // [hidden]

	// messageInputQuery is [coreLen, 4, hidden]: one learned query per loop
	// layer per message slot (q, k, v, mlp).
	messageInputQuery tensor.Array

	layers []*layerWeights

	// f32 maps a bf16 weight to its fp32 copy, for ops whose other input is
	// fp32; see keepFloat32.
	f32 map[tensor.Array]tensor.Array
}

// layerWeights is one physical decoder layer.
type layerWeights struct {
	index   int
	isLocal bool
	isLoop  bool

	// Block-residual attention. attentionInputQuery is [hidden] on local
	// layers and [3, hidden] on full layers; nil on layer 0, which is the
	// first block boundary.
	attentionInputQuery tensor.Array
	mlpInputQuery       tensor.Array // [hidden]

	inputNorm    tensor.Array // [hidden]
	postAttnNorm tensor.Array // [hidden]
	qInputNorm   tensor.Array // [hidden], full-attention layers only
	kInputNorm   tensor.Array // [hidden], full-attention layers only
	vInputNorm   tensor.Array // [hidden], full-attention layers only

	attn *attnWeights
	mlp  *moeWeights

	// Post-attention and post-MLP depthwise convs, [hidden, kernel, 1].
	postAttnConv tensor.Array
	postMLPConv  tensor.Array

	// Message gates, loop layers only. Each is a messageGateWeights set.
	qMessageGate   *messageGateWeights
	kMessageGate   *messageGateWeights
	vMessageGate   *messageGateWeights
	mlpMessageGate *messageGateWeights
}

// attnWeights holds one layer's attention projections and per-head state.
type attnWeights struct {
	numHeads   int
	numKVHeads int
	headDim    int

	// inProj is q, gate, r and sink merged into one projection, since all
	// four read the q input; local layers append k and v, which read the
	// same input whenever no loop messages are mixed in. inSplit holds the
	// cumulative output widths, in that order.
	inProj  *llm.Linear
	inSplit []int
	// inProjQ is inProj's q, gate, r and sink rows alone, for a local layer
	// whose k and v inputs differ from q's.
	inProjQ *llm.Linear

	kProj *llm.Linear // [hidden, kvHeads*headDim]
	vProj *llm.Linear // [hidden, kvHeads*headDim]
	oProj *llm.Linear // [heads*headDim, hidden]

	// Per-head learned scale and clip state.
	qScale   tensor.Array // [heads, headDim]
	relScale tensor.Array // [heads, dRel]
	relProj  tensor.Array // [dRel, relExtent]
	// relProjRows is relProj transposed, [relExtent, dRel]: one key's
	// projection column as a contiguous row for the decode attention.
	relProjRows tensor.Array

	// Depthwise convs on K and V.
	kConv *shortConvWeights
	vConv *shortConvWeights
}

// shortConvWeights is either a static depthwise conv (local layers) or a
// dynamic one whose taps are mixed per token (full-attention layers).
type shortConvWeights struct {
	static tensor.Array // [kernel, hidden], nil for dynamic convs

	// Dynamic conv: per-token taps derived from the layer input.
	dynamicProj *llm.Linear // [hidden, kvHeads*kernel]
}

// moeWeights is one layer's sparse MoE block.
type moeWeights struct {
	gate     *llm.Linear  // [hidden, numExperts]
	gateBias tensor.Array // [numExperts], e_score_correction_bias
	// gateBF16 is the router as bfloat16 when that loses nothing, which
	// halves the one-token router's reads; else nil.
	gateBF16 tensor.Array

	// Expert weights, packed as 3-D tensors [numExperts, out, in].
	gateUp *expertWeight // [E, 2*inter, hidden]
	down   *expertWeight // [E, hidden, inter]
}

// expertWeight is a quantized expert tensor plus its per-expert global scale.
type expertWeight struct {
	packed    tensor.Array // U32 / U8 packed
	scales    tensor.Array
	globalSc  tensor.Array // [numExperts]
	groupSize int
	bits      int
	mode      string
}

// messageGateWeights mixes a hidden state with a message from the previous
// loop pass: (1 - tanh(forget)) * x + tanh(message) * message.
type messageGateWeights struct {
	down *llm.Linear // [2*hidden, rank]
	up   *llm.Linear // [rank, 2*hidden]: forget_gate_proj then message_gate_proj

	// downRows is down's weight as row-major [rank, 2*hidden], one output
	// per row, for the fused one-token gate.
	downRows tensor.Array
}

func loadWeights(path string, cfg *Config, b tensor.Backend, s tensor.Stream) (*weights, error) {
	sf, err := llm.OpenSafetensors(path)
	if err != nil {
		return nil, err
	}
	defer sf.Release()

	p := cfg.WeightPrefix
	w := &weights{layers: make([]*layerWeights, cfg.NumHiddenLayers)}

	// A checkpoint that fails partway through leaves the tensors loaded so
	// far pinned on the GPU, so release them before returning the error.
	ok := false
	defer func() {
		if !ok {
			w.free()
		}
	}()

	w.embedTokens, err = llm.LoadEmbedding(sf, p+"embed_tokens.weight", b, s, quantOf(cfg))
	if err != nil {
		return nil, fmt.Errorf("embed_tokens: %w", err)
	}
	if w.lmHead, err = llm.LoadEmbedding(sf, "lm_head.weight", b, s, quantOf(cfg)); err != nil {
		return nil, fmt.Errorf("lm_head: %w", err)
	}
	if w.embedNorm, err = sf.Get(p+"embed_norm.weight", b, s); err != nil {
		return nil, fmt.Errorf("embed_norm: %w", err)
	}
	if w.finalNorm, err = sf.Get(p+"norm.weight", b, s); err != nil {
		return nil, fmt.Errorf("norm: %w", err)
	}
	if w.finalInputQuery, err = sf.Get(p+"final_input.query", b, s); err != nil {
		return nil, fmt.Errorf("final_input.query: %w", err)
	}
	if w.messageInputQuery, err = sf.Get(p+"message_input.query", b, s); err != nil {
		return nil, fmt.Errorf("message_input.query: %w", err)
	}

	for i := 0; i < cfg.NumHiddenLayers; i++ {
		lw, err := loadLayer(sf, cfg, i, b, s)
		if err != nil {
			w.free()
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		w.layers[i] = lw
	}
	ok = true
	return w, nil
}

func loadLayer(sf *llm.SafetensorsFile, cfg *Config, i int, b tensor.Backend, s tensor.Stream) (*layerWeights, error) {
	p := fmt.Sprintf("%slayers.%d", cfg.WeightPrefix, i)
	lw := &layerWeights{
		index:   i,
		isLocal: cfg.LocalLayer[i],
		isLoop:  cfg.isLoopLayer(i),
	}
	var err error

	// Local layers normalize once (input_layernorm) and share it across q, k
	// and v; full-attention layers have a separate norm for each.
	if lw.isLocal {
		if lw.inputNorm, err = sf.Get(p+".input_layernorm.weight", b, s); err != nil {
			return nil, fmt.Errorf("input_layernorm: %w", err)
		}
	} else {
		if lw.qInputNorm, err = sf.Get(p+".q_input_layernorm.weight", b, s); err != nil {
			return nil, fmt.Errorf("q_input_layernorm: %w", err)
		}
		if lw.kInputNorm, err = sf.Get(p+".k_input_layernorm.weight", b, s); err != nil {
			return nil, fmt.Errorf("k_input_layernorm: %w", err)
		}
		if lw.vInputNorm, err = sf.Get(p+".v_input_layernorm.weight", b, s); err != nil {
			return nil, fmt.Errorf("v_input_layernorm: %w", err)
		}
	}
	lw.postAttnNorm, err = sf.Get(p+".post_attention_layernorm.weight", b, s)
	if err != nil {
		return nil, fmt.Errorf("post_attention_layernorm: %w", err)
	}

	// Layer 0 has no attention_input: it is the first block boundary, so its
	// attention output starts a new block rather than reading prior ones.
	if sf.Has(p + ".attention_input.query") {
		lw.attentionInputQuery, err = sf.Get(p+".attention_input.query", b, s)
		if err != nil {
			return nil, fmt.Errorf("attention_input.query: %w", err)
		}
	}
	if lw.mlpInputQuery, err = sf.Get(p+".mlp_input.query", b, s); err != nil {
		return nil, fmt.Errorf("mlp_input.query: %w", err)
	}

	if lw.attn, err = loadAttention(sf, cfg, i, p, b, s); err != nil {
		return nil, err
	}
	if lw.mlp, err = loadMoE(sf, cfg, p, b, s); err != nil {
		return nil, err
	}

	if lw.postAttnConv, err = sf.Get(p+".post_attention_convolution.conv1d.weight", b, s); err != nil {
		return nil, fmt.Errorf("post_attention_convolution: %w", err)
	}
	if lw.postMLPConv, err = sf.Get(p+".post_mlp_convolution.conv1d.weight", b, s); err != nil {
		return nil, fmt.Errorf("post_mlp_convolution: %w", err)
	}

	if lw.isLoop {
		if lw.qMessageGate, err = loadMessageGate(sf, p+".q_message_gate", b, s); err != nil {
			return nil, err
		}
		if lw.kMessageGate, err = loadMessageGate(sf, p+".k_message_gate", b, s); err != nil {
			return nil, err
		}
		if lw.vMessageGate, err = loadMessageGate(sf, p+".v_message_gate", b, s); err != nil {
			return nil, err
		}
		if lw.mlpMessageGate, err = loadMessageGate(sf, p+".mlp_message_gate", b, s); err != nil {
			return nil, err
		}
	}
	return lw, nil
}

func loadAttention(sf *llm.SafetensorsFile, cfg *Config, i int, p string, b tensor.Backend, s tensor.Stream) (*attnWeights, error) {
	a := &attnWeights{}
	if cfg.LocalLayer[i] {
		a.numHeads = cfg.SWANumHeads
		a.numKVHeads = cfg.SWANumKVHeads
		a.headDim = cfg.SWAHeadDim
	} else {
		a.numHeads = cfg.NumAttentionHeads
		a.numKVHeads = cfg.NumKVHeads
		a.headDim = cfg.HeadDim
	}

	ap := p + ".self_attn"
	var err error
	qProj, err := llm.LoadLinear(sf, ap+".q_proj.weight", b, s, quantOf(cfg))
	if err != nil {
		return nil, fmt.Errorf("q_proj: %w", err)
	}
	defer qProj.Free()
	if a.kProj, err = llm.LoadLinear(sf, ap+".k_proj.weight", b, s, quantOf(cfg)); err != nil {
		return nil, fmt.Errorf("k_proj: %w", err)
	}
	if a.vProj, err = llm.LoadLinear(sf, ap+".v_proj.weight", b, s, quantOf(cfg)); err != nil {
		return nil, fmt.Errorf("v_proj: %w", err)
	}
	if a.oProj, err = llm.LoadLinear(sf, ap+".o_proj.weight", b, s, quantOf(cfg)); err != nil {
		return nil, fmt.Errorf("o_proj: %w", err)
	}
	gate, err := llm.LoadLinear(sf, ap+".gate_proj.weight", b, s, quantOf(cfg))
	if err != nil {
		return nil, fmt.Errorf("gate_proj: %w", err)
	}
	defer gate.Free()
	sink, err := llm.LoadLinear(sf, ap+".sink_proj.weight", b, s, quantOf(cfg))
	if err != nil {
		return nil, fmt.Errorf("sink_proj: %w", err)
	}
	defer sink.Free()
	rel, err := llm.LoadLinear(sf, ap+".r_proj.weight", b, s, quantOf(cfg))
	if err != nil {
		return nil, fmt.Errorf("r_proj: %w", err)
	}
	defer rel.Free()

	// At decode every projection is its own kernel launch, and the launch,
	// not the weight read, is what they cost.
	parts := []*llm.Linear{qProj, gate, rel, sink}
	if cfg.LocalLayer[i] {
		parts = append(parts, a.kProj, a.vProj)
	}
	if a.inProj, err = llm.MergeLinears(b, s, parts...); err != nil {
		return nil, fmt.Errorf("merge input projections: %w", err)
	}
	width := 0
	for _, l := range parts {
		width += outDim(l)
		a.inSplit = append(a.inSplit, width)
	}

	if a.qScale, err = sf.Get(ap+".q_l2_clip.scale", b, s); err != nil {
		return nil, fmt.Errorf("q_l2_clip.scale: %w", err)
	}
	if a.relScale, err = sf.Get(ap+".rel_l2_clip.scale", b, s); err != nil {
		return nil, fmt.Errorf("rel_l2_clip.scale: %w", err)
	}
	if a.relProj, err = sf.Get(ap+".rel_logits_proj.proj", b, s); err != nil {
		return nil, fmt.Errorf("rel_logits_proj.proj: %w", err)
	}
	if a.relProjRows, err = rowMajorTranspose(a.relProj, b, s); err != nil {
		return nil, fmt.Errorf("rel_logits_proj.proj rows: %w", err)
	}

	if a.kConv, err = loadShortConv(sf, cfg, ap+".k_sconv", i, b, s); err != nil {
		return nil, fmt.Errorf("k_sconv: %w", err)
	}
	if a.vConv, err = loadShortConv(sf, cfg, ap+".v_sconv", i, b, s); err != nil {
		return nil, fmt.Errorf("v_sconv: %w", err)
	}
	return a, nil
}

func loadShortConv(sf *llm.SafetensorsFile, cfg *Config, p string, i int, b tensor.Backend, s tensor.Stream) (*shortConvWeights, error) {
	c := &shortConvWeights{}
	var err error
	if cfg.LocalLayer[i] {
		// Local layers use a plain depthwise conv.
		c.static, err = sf.Get(p+".conv1d.weight", b, s)
		return c, err
	}
	// Full-attention layers mix a static tap bank with per-token taps.
	if c.static, err = sf.Get(p+".static_weight", b, s); err != nil {
		return nil, fmt.Errorf("static_weight: %w", err)
	}
	if c.dynamicProj, err = llm.LoadLinear(sf, p+".weight_proj.weight", b, s, quantOf(cfg)); err != nil {
		return nil, fmt.Errorf("weight_proj: %w", err)
	}
	if err := c.dynamicProj.EnableMatVec(b, s); err != nil {
		return nil, fmt.Errorf("weight_proj: %w", err)
	}
	return c, nil
}

// bf16Exact returns an evaluated bfloat16 copy of the fp32 array w when
// every value converts exactly, else nil.
func bf16Exact(w tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	if w == nil || w.Dtype() != tensor.Float32 {
		return nil, nil
	}
	d, err := w.Float32Data()
	if err != nil {
		return nil, err
	}
	for _, v := range d {
		if math.Float32bits(v)&0xffff != 0 {
			return nil, nil
		}
	}
	h, err := b.AsType(w, tensor.BFloat16, s)
	if err != nil {
		return nil, err
	}
	if err := h.Eval(); err != nil {
		h.Free()
		return nil, err
	}
	return h, nil
}

func loadMoE(sf *llm.SafetensorsFile, cfg *Config, p string, b tensor.Backend, s tensor.Stream) (*moeWeights, error) {
	m := &moeWeights{}
	mp := p + ".mlp"
	var err error

	// The router stays in fp32; the reference's cast_predicate excludes it
	// from quantization.
	if m.gate, err = llm.LoadLinear(sf, mp+".gate.weight", b, s, nil); err != nil {
		return nil, fmt.Errorf("moe gate: %w", err)
	}
	if err := m.gate.EnableMatVec(b, s); err != nil {
		return nil, fmt.Errorf("moe gate: %w", err)
	}
	if m.gateBF16, err = bf16Exact(m.gate.W(), b, s); err != nil {
		return nil, fmt.Errorf("moe gate: %w", err)
	}
	if m.gateBias, err = sf.Get(mp+".gate.e_score_correction_bias", b, s); err != nil {
		return nil, fmt.Errorf("moe gate bias: %w", err)
	}
	if m.gateUp, err = loadExpertWeight(sf, mp+".experts.gate_up_proj", b, s); err != nil {
		return nil, fmt.Errorf("moe gate_up_proj: %w", err)
	}
	if m.down, err = loadExpertWeight(sf, mp+".experts.down_proj", b, s); err != nil {
		return nil, fmt.Errorf("moe down_proj: %w", err)
	}
	return m, nil
}

// expertMode derives the MLX quant mode, bit width and group size for an
// expert tensor from its packed weight and scale shapes rather than from the
// config, because the checkpoint mixes quant schemes across layers (NVFP4 on
// the early experts, MXFP8 on the last four) while config.json carries only
// the affine scheme used for the dense weights.
//
// The logical tensor is [E, out, in]. The packed weight's last axis holds
// 32-bit words, so bits = words*32/in. The scale grid's last axis holds one
// scale per group, so groupSize = in/scaleCols.
func expertMode(packed, scales tensor.Array) (mode string, bits, groupSize int) {
	ps, ss := packed.Shape(), scales.Shape()
	if len(ps) < 2 || len(ss) < 2 {
		return "affine", 4, 64
	}
	words := ps[len(ps)-1]
	scaleCols := ss[len(ss)-1]
	if scaleCols == 0 || words == 0 {
		return "affine", 4, 64
	}
	// Packed words are 32-bit in this checkpoint; a byte-packed export would
	// need 8 bits per word instead.
	wordBits := 32
	if packed.Dtype() == tensor.UInt8 {
		wordBits = 8
	}

	// in = scaleCols * groupSize and in = words*32/bits, so
	// bits/groupSize = words*32/(scaleCols*in). Solve by trying the block
	// widths MLX supports.
	for _, g := range []int{16, 32, 64, 128} {
		in := scaleCols * g
		if in == 0 || words*wordBits%in != 0 {
			continue
		}
		b := words * wordBits / in
		if b != 4 && b != 8 {
			continue
		}
		m := "affine"
		if scales.Dtype() == tensor.UInt8 {
			// A byte-wide scale grid with a per-expert global scale is the
			// narrow-float family, not affine.
			if b == 4 {
				m = "nvfp4"
			} else {
				m = "mxfp8"
			}
		}
		return m, b, g
	}
	return "affine", 4, 64
}

func loadExpertWeight(sf *llm.SafetensorsFile, base string, b tensor.Backend, s tensor.Stream) (*expertWeight, error) {
	e := &expertWeight{}
	var err error
	if e.packed, err = sf.Get(base+".weight", b, s); err != nil {
		return nil, fmt.Errorf("weight: %w", err)
	}
	if e.scales, err = sf.Get(base+".scales", b, s); err != nil {
		return nil, fmt.Errorf("scales: %w", err)
	}
	if sf.Has(base + ".global_scale") {
		if e.globalSc, err = sf.Get(base+".global_scale", b, s); err != nil {
			return nil, fmt.Errorf("global_scale: %w", err)
		}
	}
	e.mode, e.bits, e.groupSize = expertMode(e.packed, e.scales)
	return e, nil
}

func loadMessageGate(sf *llm.SafetensorsFile, p string, b tensor.Backend, s tensor.Stream) (*messageGateWeights, error) {
	g := &messageGateWeights{}
	var err error
	// The gate projections are small and not quantized; the checkpoint
	// stores down_proj in bf16 and the two up projections in fp32.
	if g.down, err = llm.LoadLinear(sf, p+".down_proj.weight", b, s, nil); err != nil {
		return nil, fmt.Errorf("%s down_proj: %w", p, err)
	}
	forget, err := llm.LoadLinear(sf, p+".forget_gate_proj.weight", b, s, nil)
	if err != nil {
		return nil, fmt.Errorf("%s forget_gate_proj: %w", p, err)
	}
	defer forget.Free()
	message, err := llm.LoadLinear(sf, p+".message_gate_proj.weight", b, s, nil)
	if err != nil {
		return nil, fmt.Errorf("%s message_gate_proj: %w", p, err)
	}
	defer message.Free()
	if g.up, err = llm.MergeLinears(b, s, forget, message); err != nil {
		return nil, fmt.Errorf("%s merge gate projections: %w", p, err)
	}
	if wT := g.down.WT(); wT != nil && len(wT.Shape()) == 2 {
		if g.downRows, err = rowMajorTranspose(wT, b, s); err != nil {
			return nil, fmt.Errorf("%s down_proj rows: %w", p, err)
		}
	}
	return g, nil
}

// rowMajorTranspose returns w [a, b] transposed into a packed [b, a] array:
// a transpose is only a strided view, and reshaping one copies it out in
// row-major order.
func rowMajorTranspose(w tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	ws := w.Shape()
	t, err := b.Transpose(w, s)
	if err != nil {
		return nil, err
	}
	defer t.Free()
	flat, err := b.Reshape(t, []int{ws[0] * ws[1]}, s)
	if err != nil {
		return nil, err
	}
	defer flat.Free()
	out, err := b.Reshape(flat, []int{ws[1], ws[0]}, s)
	if err != nil {
		return nil, err
	}
	if err := out.Eval(); err != nil {
		out.Free()
		return nil, err
	}
	return out, nil
}

func quantOf(cfg *Config) *llm.QuantConfig {
	if cfg.Quantization == nil {
		return nil
	}
	return &llm.QuantConfig{
		GroupSize: cfg.Quantization.GroupSize,
		Bits:      cfg.Quantization.Bits,
		Mode:      cfg.Quantization.Mode,
	}
}

func (w *weights) free() {
	for _, c := range w.f32 {
		c.Free()
	}
	w.f32 = nil
	if w.embedTokens != nil {
		w.embedTokens.Free()
	}
	if w.lmHead != nil {
		w.lmHead.Free()
	}
	freeArr(w.embedNorm)
	freeArr(w.finalNorm)
	freeArr(w.finalInputQuery)
	freeArr(w.messageInputQuery)
	for _, lw := range w.layers {
		if lw != nil {
			lw.free()
		}
	}
}

func (lw *layerWeights) free() {
	freeArr(lw.attentionInputQuery)
	freeArr(lw.mlpInputQuery)
	freeArr(lw.inputNorm)
	freeArr(lw.postAttnNorm)
	freeArr(lw.qInputNorm)
	freeArr(lw.kInputNorm)
	freeArr(lw.vInputNorm)
	freeArr(lw.postAttnConv)
	freeArr(lw.postMLPConv)
	if lw.attn != nil {
		lw.attn.free()
	}
	if lw.mlp != nil {
		lw.mlp.free()
	}
	for _, g := range []*messageGateWeights{lw.qMessageGate, lw.kMessageGate, lw.vMessageGate, lw.mlpMessageGate} {
		if g != nil {
			g.free()
		}
	}
}

func (a *attnWeights) free() {
	for _, l := range []*llm.Linear{a.inProj, a.inProjQ, a.kProj, a.vProj, a.oProj} {
		if l != nil {
			l.Free()
		}
	}
	freeArr(a.qScale)
	freeArr(a.relScale)
	freeArr(a.relProj)
	freeArr(a.relProjRows)
	if a.kConv != nil {
		a.kConv.free()
	}
	if a.vConv != nil {
		a.vConv.free()
	}
}

func (c *shortConvWeights) free() {
	freeArr(c.static)
	if c.dynamicProj != nil {
		c.dynamicProj.Free()
	}
}

func (m *moeWeights) free() {
	if m.gate != nil {
		m.gate.Free()
	}
	freeArr(m.gateBias)
	freeArr(m.gateBF16)
	if m.gateUp != nil {
		m.gateUp.free()
	}
	if m.down != nil {
		m.down.free()
	}
}

func (e *expertWeight) free() {
	freeArr(e.packed)
	freeArr(e.scales)
	freeArr(e.globalSc)
}

func (g *messageGateWeights) free() {
	for _, l := range []*llm.Linear{g.down, g.up} {
		if l != nil {
			l.Free()
		}
	}
	freeArr(g.downRows)
}

func freeArr(a tensor.Array) {
	if a != nil {
		a.Free()
	}
}

// outDim is a projection's output width.
func outDim(l *llm.Linear) int {
	if l.IsQuantized() {
		return l.QW().Shape()[0]
	}
	return l.WT().Shape()[1]
}

// keepFloat32 builds fp32 copies of the weights the forward pass combines
// with fp32 activations: the norm weights and relative projections, kept in
// w.f32, and the projections' parameters, kept by each Linear. MLX would
// otherwise cast each of them on every call, about 700 kernel launches per
// decode step. The products are unchanged: MLX computes them in fp32 anyway.
func (w *weights) keepFloat32(b tensor.Backend, s tensor.Stream) error {
	w.f32 = map[tensor.Array]tensor.Array{}
	arrays := []tensor.Array{w.embedNorm, w.finalNorm}
	var linears []*llm.Linear
	for _, lw := range w.layers {
		arrays = append(arrays, lw.inputNorm, lw.postAttnNorm, lw.qInputNorm, lw.kInputNorm, lw.vInputNorm)
		if a := lw.attn; a != nil {
			arrays = append(arrays, a.relProj)
			linears = append(linears, a.inProj, a.kProj, a.vProj, a.oProj)
			for _, c := range []*shortConvWeights{a.kConv, a.vConv} {
				if c != nil {
					linears = append(linears, c.dynamicProj)
				}
			}
		}
		if lw.mlp != nil {
			linears = append(linears, lw.mlp.gate)
		}
		for _, g := range []*messageGateWeights{lw.qMessageGate, lw.kMessageGate, lw.vMessageGate, lw.mlpMessageGate} {
			if g != nil {
				linears = append(linears, g.down, g.up)
			}
		}
	}
	for _, a := range arrays {
		if a == nil || w.f32[a] != nil {
			continue
		}
		c, err := llm.Float32Copy(a, b, s)
		if err != nil {
			return err
		}
		if c != a {
			w.f32[a] = c
		}
	}
	for _, l := range linears {
		if l == nil {
			continue
		}
		if err := l.KeepFloat32(b, s); err != nil {
			return err
		}
	}
	if w.lmHead != nil {
		return w.lmHead.KeepFloat32(b, s)
	}
	return nil
}

// sliceQueryProjections builds inProjQ for the local layers, after
// keepFloat32 so the views share the fp32 parameter copies.
func (w *weights) sliceQueryProjections(b tensor.Backend, s tensor.Stream) error {
	for _, lw := range w.layers {
		a := lw.attn
		if a == nil || len(a.inSplit) != 6 || !a.inProj.IsQuantized() {
			continue
		}
		q, err := a.inProj.RowRange(b, s, 0, a.inSplit[3])
		if err != nil {
			return fmt.Errorf("layer %d query projections: %w", lw.index, err)
		}
		a.inProjQ = q
	}
	return nil
}

// float32For returns weight's fp32 copy when x is fp32 and one was kept,
// else weight.
func (w *weights) float32For(weight, x tensor.Array) tensor.Array {
	if x.Dtype() == tensor.Float32 && weight != nil {
		if c, ok := w.f32[weight]; ok {
			return c
		}
	}
	return weight
}
