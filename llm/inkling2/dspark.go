//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// Inkling 2 checkpoints bundle a DSpark speculative drafter in a separate
// mtp.safetensors, described by config.json's mtp_config. mlx-community
// conversions drop it; the thinkingmachines originals carry it. The head is
// a 3-layer bidirectional block transformer that cross-attends to the
// target's hidden states at four tapped layer visits (target_layer_ids), so
// one pass drafts a whole block of tokens. A rank-256 GRU over the
// previously drafted token adds a vocabulary bias to each block row.
//
// Ported from the MLX references (mlx-vlm speculative/drafters/inkling2_dspark,
// ARahim3/mlx-dspark inkling.py), which follow vLLM's Inkling 2 DSpark.

// dsparkConfig is the mtp_config block of config.json.
type dsparkConfig struct {
	HiddenSize        int     `json:"hidden_size"`
	NumHiddenLayers   int     `json:"num_hidden_layers"`
	NumAttentionHeads int     `json:"num_attention_heads"`
	NumKVHeads        int     `json:"num_key_value_heads"`
	HeadDim           int     `json:"head_dim"`
	IntermediateSize  int     `json:"intermediate_size"`
	RMSNormEPS        float64 `json:"rms_norm_eps"`
	RopeTheta         float64 `json:"rope_theta"`
	LocalLayerIDs     []int   `json:"local_layer_ids"`
	SlidingWindow     int     `json:"sliding_window_size"`
	BlockSize         int     `json:"block_size"`
	MarkovRank        int     `json:"markov_rank"`
	MarkovHeadType    string  `json:"markov_head_type"`
	TargetLayerIDs    []int   `json:"target_layer_ids"`
}

// dsparkWeights is the mtp.safetensors content. Every tensor is bf16.
type dsparkWeights struct {
	layers     []*dsparkLayerWeights
	norm       tensor.Array // [H]
	fuseWeight tensor.Array // [numLayers+1, numTaps]
	maskEmbed  tensor.Array // [H]
	markov     *dsparkMarkovWeights
}

type dsparkLayerWeights struct {
	inputNorm    tensor.Array // [H]
	postAttnNorm tensor.Array // [H]
	dflareNorm   tensor.Array // [H]
	qNorm        tensor.Array // [headDim]
	kNorm        tensor.Array // [headDim]
	kNormCtx     tensor.Array // [headDim]
	qProj        *llm.Linear
	kProj        *llm.Linear
	vProj        *llm.Linear
	kProjCtx     *llm.Linear
	vProjCtx     *llm.Linear
	oProj        *llm.Linear
	gateProj     *llm.Linear
	upProj       *llm.Linear
	downProj     *llm.Linear
	local        bool
}

type dsparkMarkovWeights struct {
	w1         tensor.Array // [V, rank]: embedding of the previously drafted token
	recW       *llm.Linear  // [2r -> 3r], the recurrent half of rnn_proj
	ctxW       *llm.Linear  // [2h -> 3r], the context half of rnn_proj
	bias       tensor.Array // [3r] fp32
	hiddenOut  *llm.Linear  // [r -> h]
	hiddenBias tensor.Array // [h]
	dflareNorm tensor.Array // [h]
	// fold is lm_head · hidden_out, precomputed once so a draft step turns
	// the rank-r latent into a vocabulary bias with one small matmul.
	fold  tensor.Array // [V, r]
	foldB tensor.Array // [V]
}

func (w *dsparkWeights) free() {
	for _, l := range w.layers {
		l.free()
	}
	freeArr(w.norm)
	freeArr(w.fuseWeight)
	freeArr(w.maskEmbed)
	if w.markov != nil {
		freeArr(w.markov.w1)
		freeArr(w.markov.bias)
		freeArr(w.markov.hiddenBias)
		freeArr(w.markov.dflareNorm)
		freeArr(w.markov.fold)
		freeArr(w.markov.foldB)
		if w.markov.recW != nil {
			w.markov.recW.Free()
		}
		if w.markov.ctxW != nil {
			w.markov.ctxW.Free()
		}
		if w.markov.hiddenOut != nil {
			w.markov.hiddenOut.Free()
		}
	}
}

func (l *dsparkLayerWeights) free() {
	for _, p := range []*llm.Linear{l.qProj, l.kProj, l.vProj, l.kProjCtx, l.vProjCtx, l.oProj, l.gateProj, l.upProj, l.downProj} {
		if p != nil {
			p.Free()
		}
	}
	freeArr(l.inputNorm)
	freeArr(l.postAttnNorm)
	freeArr(l.dflareNorm)
	freeArr(l.qNorm)
	freeArr(l.kNorm)
	freeArr(l.kNormCtx)
}

// dsparkHead is the drafter at runtime: weights plus the per-layer context
// K/V accumulated from committed target tokens.
type dsparkHead struct {
	cfg     *dsparkConfig
	w       *dsparkWeights
	b       tensor.Backend
	s       tensor.Stream
	numTaps int
	hidden  int
	rank    int
	eps     float32

	// Context K/V per layer, [1, nKV, T, headDim]. Only committed tokens
	// enter it; a draft block's own K/V are concatenated on each round.
	kCtx, vCtx []tensor.Array
	ctxLen     int
	// fRnn is the Markov-mixed features of the newest context row, [1, H].
	fRnn tensor.Array
	// cap is the target's final_logit_softcapping, applied to draft logits.
	cap float32
	// scalars caches the 0-dim float32 constants the draft uses.
	scalars map[float32]tensor.Array
	// ones caches the 1 constant per dtype for the GRU's (1 - gate).
	ones map[tensor.Dtype]tensor.Array
}

// scalar returns a [1,1] float32 constant, creating it once.
func (d *dsparkHead) scalar(v float32) (tensor.Array, error) {
	if d.scalars == nil {
		d.scalars = map[float32]tensor.Array{}
	}
	if a, ok := d.scalars[v]; ok {
		return a, nil
	}
	a, err := d.b.NewArrayFromFloat32([]float32{v}, []int{1, 1})
	if err != nil {
		return nil, err
	}
	d.scalars[v] = a
	return a, nil
}

// one returns a [1, rank] constant of ones in dt.
func (d *dsparkHead) one(dt tensor.Dtype) (tensor.Array, error) {
	if d.ones == nil {
		d.ones = map[tensor.Dtype]tensor.Array{}
	}
	if a, ok := d.ones[dt]; ok {
		return a, nil
	}
	data := make([]float32, d.rank)
	for i := range data {
		data[i] = 1
	}
	a, err := d.b.NewArrayFromFloat32(data, []int{1, d.rank})
	if err != nil {
		return nil, err
	}
	if dt != tensor.Float32 {
		c, err := d.b.AsType(a, dt, d.s)
		a.Free()
		if err != nil {
			return nil, err
		}
		a = c
	}
	d.ones[dt] = a
	return a, nil
}

// setStream moves the head to s. Constants cached on the old stream are
// dropped so they are rebuilt on the new one.
func (d *dsparkHead) setStream(s tensor.Stream) {
	d.s = s
	for _, a := range d.scalars {
		a.Free()
	}
	for _, a := range d.ones {
		a.Free()
	}
	d.scalars, d.ones = nil, nil
}

func (d *dsparkHead) free() {
	d.resetContext()
	for _, a := range d.scalars {
		a.Free()
	}
	for _, a := range d.ones {
		a.Free()
	}
	d.scalars, d.ones = nil, nil
	d.w.free()
}

func (d *dsparkHead) resetContext() {
	for i := range d.kCtx {
		freeArr(d.kCtx[i])
		freeArr(d.vCtx[i])
		d.kCtx[i], d.vCtx[i] = nil, nil
	}
	freeArr(d.fRnn)
	d.fRnn = nil
	d.ctxLen = 0
}

// maxDraft is the most tokens one round can propose.
func (d *dsparkHead) maxDraft() int { return d.cfg.BlockSize - 1 }

// loadDSparkHead loads the bundled drafter when the checkpoint directory
// carries one. It returns (nil, nil) when there is none. project is the
// target's vocabulary head, used to precompute the Markov fold.
func loadDSparkHead(dir string, b tensor.Backend, s tensor.Stream, project func(tensor.Array) (tensor.Array, error)) (*dsparkHead, error) {
	// InitWeights receives the checkpoint path, which is the weights file
	// (or the name the shards answer to), not its directory.
	if filepath.Ext(dir) == ".safetensors" {
		dir = filepath.Dir(dir)
	}
	headPath := filepath.Join(dir, "mtp.safetensors")
	if _, err := os.Stat(headPath); err != nil {
		return nil, nil
	}
	cfgData, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("inkling2: dspark: config: %w", err)
	}
	var outer struct {
		MTP *dsparkConfig `json:"mtp_config"`
	}
	if err := json.Unmarshal(cfgData, &outer); err != nil {
		return nil, fmt.Errorf("inkling2: dspark: config: %w", err)
	}
	cfg := outer.MTP
	if cfg == nil {
		return nil, nil
	}
	if cfg.MarkovHeadType != "rnn_hidden" {
		return nil, fmt.Errorf("inkling2: dspark: unsupported markov_head_type %q", cfg.MarkovHeadType)
	}
	if len(cfg.TargetLayerIDs) < 2 {
		return nil, fmt.Errorf("inkling2: dspark: invalid target_layer_ids %v", cfg.TargetLayerIDs)
	}

	sf, err := llm.OpenSafetensors(headPath)
	if err != nil {
		return nil, fmt.Errorf("inkling2: dspark: open: %w", err)
	}
	defer sf.Close()

	w := &dsparkWeights{}
	fail := func(err error) (*dsparkHead, error) {
		w.free()
		return nil, fmt.Errorf("inkling2: dspark: %w", err)
	}
	lin := func(name string) (*llm.Linear, error) {
		return llm.LoadLinear(sf, name+".weight", b, s, nil)
	}
	arr := func(name string) (tensor.Array, error) {
		return sf.Get(name, b, s)
	}

	local := make([]bool, cfg.NumHiddenLayers)
	for _, id := range cfg.LocalLayerIDs {
		if id >= 0 && id < len(local) {
			local[id] = true
		}
	}
	for i := 0; i < cfg.NumHiddenLayers; i++ {
		p := fmt.Sprintf("layers.%d", i)
		lw := &dsparkLayerWeights{local: local[i]}
		if lw.inputNorm, err = arr(p + ".input_layernorm.weight"); err != nil {
			return fail(err)
		}
		if lw.postAttnNorm, err = arr(p + ".post_attention_layernorm.weight"); err != nil {
			return fail(err)
		}
		if lw.dflareNorm, err = arr(p + ".dflare_norm.weight"); err != nil {
			return fail(err)
		}
		if lw.qNorm, err = arr(p + ".self_attn.q_norm.weight"); err != nil {
			return fail(err)
		}
		if lw.kNorm, err = arr(p + ".self_attn.k_norm.weight"); err != nil {
			return fail(err)
		}
		if lw.kNormCtx, err = arr(p + ".self_attn.k_norm_ctx.weight"); err != nil {
			return fail(err)
		}
		if lw.qProj, err = lin(p + ".self_attn.q_proj"); err != nil {
			return fail(err)
		}
		if lw.kProj, err = lin(p + ".self_attn.k_proj"); err != nil {
			return fail(err)
		}
		if lw.vProj, err = lin(p + ".self_attn.v_proj"); err != nil {
			return fail(err)
		}
		if lw.kProjCtx, err = lin(p + ".self_attn.k_proj_ctx"); err != nil {
			return fail(err)
		}
		if lw.vProjCtx, err = lin(p + ".self_attn.v_proj_ctx"); err != nil {
			return fail(err)
		}
		if lw.oProj, err = lin(p + ".self_attn.o_proj"); err != nil {
			return fail(err)
		}
		if lw.gateProj, err = lin(p + ".mlp.gate_proj"); err != nil {
			return fail(err)
		}
		if lw.upProj, err = lin(p + ".mlp.up_proj"); err != nil {
			return fail(err)
		}
		if lw.downProj, err = lin(p + ".mlp.down_proj"); err != nil {
			return fail(err)
		}
		w.layers = append(w.layers, lw)
	}
	if w.norm, err = arr("norm.weight"); err != nil {
		return fail(err)
	}
	if w.fuseWeight, err = arr("fuse_weight"); err != nil {
		return fail(err)
	}
	if w.maskEmbed, err = arr("mask_embed"); err != nil {
		return fail(err)
	}
	mk := &dsparkMarkovWeights{}
	if mk.w1, err = arr("markov_head.markov_w1.weight"); err != nil {
		return fail(err)
	}
	rnnW, err := lin("markov_head.rnn_proj")
	if err != nil {
		return fail(err)
	}
	// rnn_proj.weight is [3r, 2r+2h]; LoadLinear's wT is [2r+2h, 3r]. The
	// recurrent half reads [state ‖ w1[prev]], the context half [x ‖ f_rnn].
	twoR := 2 * cfg.MarkovRank
	recWT, err := sliceRows(rnnW.WT(), 0, twoR, b, s)
	if err != nil {
		rnnW.Free()
		return fail(err)
	}
	ctxWT, err := sliceRows(rnnW.WT(), twoR, rnnW.WT().Shape()[0], b, s)
	if err != nil {
		recWT.Free()
		rnnW.Free()
		return fail(err)
	}
	rnnW.Free()
	mk.recW, mk.ctxW = llm.NewLinearFull(recWT), llm.NewLinearFull(ctxWT)
	if mk.bias, err = sf.Get("markov_head.rnn_proj.bias", b, s); err != nil {
		return fail(err)
	}
	// Every load-time array must be materialized on the load stream: a lazy
	// one would carry that stream into graphs built later on the inference
	// thread, where it is not registered.
	biasF, err := b.AsType(mk.bias, tensor.Float32, s)
	if err != nil {
		return fail(err)
	}
	if err := biasF.Eval(); err != nil {
		biasF.Free()
		return fail(err)
	}
	mk.bias.Free()
	mk.bias = biasF
	if mk.hiddenOut, err = lin("markov_head.hidden_out"); err != nil {
		return fail(err)
	}
	if mk.hiddenBias, err = arr("markov_head.hidden_out.bias"); err != nil {
		return fail(err)
	}
	if mk.dflareNorm, err = arr("markov_head.dflare_norm.weight"); err != nil {
		return fail(err)
	}
	w.markov = mk

	d := &dsparkHead{
		cfg:     cfg,
		w:       w,
		b:       b,
		s:       s,
		numTaps: len(cfg.TargetLayerIDs),
		hidden:  cfg.HiddenSize,
		rank:    cfg.MarkovRank,
		eps:     float32(cfg.RMSNormEPS),
	}
	d.kCtx = make([]tensor.Array, cfg.NumHiddenLayers)
	d.vCtx = make([]tensor.Array, cfg.NumHiddenLayers)
	if err := d.fold(project); err != nil {
		d.free()
		return nil, err
	}
	return d, nil
}

// sliceRows returns rows [lo, hi) of a 2-D array as a new contiguous array.
func sliceRows(a tensor.Array, lo, hi int, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	if lo == 0 && hi == a.Shape()[0] {
		return b.RetainArray(a), nil
	}
	out, err := b.Slice(a, []int{lo, 0}, []int{hi, a.Shape()[1]}, []int{1, 1}, s)
	if err != nil {
		return nil, err
	}
	if err := out.Eval(); err != nil {
		out.Free()
		return nil, err
	}
	return out, nil
}

// fold precomputes lm_head · hidden_out and lm_head · hidden_out.bias.
// Linear stores weights pre-transposed as [in, out], so hidden_out's wT is
// [rank, H]; projecting it through the head gives [rank, V].
func (d *dsparkHead) fold(project func(tensor.Array) (tensor.Array, error)) error {
	b, s := d.b, d.s
	mk := d.w.markov
	foldT, err := project(mk.hiddenOut.WT())
	if err != nil {
		return fmt.Errorf("inkling2: dspark: fold: %w", err)
	}
	defer foldT.Free()
	fold, err := b.Transpose(foldT, s)
	if err != nil {
		return err
	}
	if err := fold.Eval(); err != nil {
		fold.Free()
		return err
	}
	mk.fold = fold

	bRow, err := b.Reshape(mk.hiddenBias, []int{1, d.hidden}, s)
	if err != nil {
		return err
	}
	defer bRow.Free()
	fb, err := project(bRow)
	if err != nil {
		return err
	}
	defer fb.Free()
	foldB, err := b.Reshape(fb, []int{fb.Size()}, s)
	if err != nil {
		return err
	}
	if err := foldB.Eval(); err != nil {
		foldB.Free()
		return err
	}
	mk.foldB = foldB
	return nil
}

// owner collects a computation's intermediates so early returns can free
// them all; done releases everything it still holds.
type owner struct {
	arrs []tensor.Array
}

func (o *owner) keep(a tensor.Array, err error) (tensor.Array, error) {
	if err != nil {
		return nil, err
	}
	o.arrs = append(o.arrs, a)
	return a, nil
}

// own takes ownership of an already-created array.
func (o *owner) own(a tensor.Array) tensor.Array {
	o.arrs = append(o.arrs, a)
	return a
}

func (o *owner) done() {
	for i := len(o.arrs) - 1; i >= 0; i-- {
		o.arrs[i].Free()
	}
	o.arrs = nil
}

// mix fuses the taps into the context input of one draft layer (row), or
// of the Markov head (row == len(layers)): a per-row softmax over taps,
// then RMSNorm. fused is [T, numTaps, H]; the result is [T, H] in fused's
// dtype.
func (d *dsparkHead) mix(fused tensor.Array, row int, norm tensor.Array) (tensor.Array, error) {
	b, s := d.b, d.s
	t := fused.Shape()[0]
	o := &owner{}
	defer o.done()
	feats, err := o.keep(b.Reshape(fused, []int{t, d.numTaps, d.hidden}, s))
	if err != nil {
		return nil, err
	}
	alpha, err := o.keep(b.SoftmaxAxis(d.w.fuseWeight, 1, s))
	if err != nil {
		return nil, err
	}
	aRow, err := o.keep(b.Slice(alpha, []int{row, 0}, []int{row + 1, d.numTaps}, []int{1, 1}, s))
	if err != nil {
		return nil, err
	}
	aCol, err := o.keep(b.Reshape(aRow, []int{1, d.numTaps, 1}, s))
	if err != nil {
		return nil, err
	}
	weighted, err := o.keep(b.Multiply(feats, aCol, s))
	if err != nil {
		return nil, err
	}
	mixed, err := o.keep(b.Sum(weighted, []int{1}, false, s))
	if err != nil {
		return nil, err
	}
	return b.FastRMSNorm(mixed, norm, d.eps, s)
}

// toHeads reshapes [T, heads*headDim] to [1, heads, T, headDim].
func (d *dsparkHead) toHeads(x tensor.Array, heads int) (tensor.Array, error) {
	t := x.Shape()[0]
	h, err := d.b.Reshape(x, []int{1, t, heads, d.cfg.HeadDim}, d.s)
	if err != nil {
		return nil, err
	}
	defer h.Free()
	return d.b.TransposeAxes(h, []int{0, 2, 1, 3}, d.s)
}

// updateContext appends committed rows to every layer's context K/V and
// refreshes the Markov head's newest-row features. fused is [T, numTaps, H]
// for positions ctxLen..ctxLen+T-1. Callers own fused.
func (d *dsparkHead) updateContext(fused tensor.Array) error {
	err := d.appendContext(fused)
	if err != nil {
		// The context is half-appended; drop it so the next round re-seeds
		// it from the target cache instead of reading a mixed state.
		d.resetContext()
	}
	return err
}

func (d *dsparkHead) appendContext(fused tensor.Array) error {
	b, s := d.b, d.s
	t := fused.Shape()[0]
	o := &owner{}
	defer o.done()
	for i, lw := range d.w.layers {
		ctxIn, err := o.keep(d.mix(fused, i, lw.dflareNorm))
		if err != nil {
			return fmt.Errorf("inkling2: dspark: mix layer %d: %w", i, err)
		}
		ctxIn, err = o.keep(b.AsType(ctxIn, fused.Dtype(), s))
		if err != nil {
			return err
		}
		kp, err := o.keep(lw.kProjCtx.Forward(ctxIn, b, s))
		if err != nil {
			return err
		}
		k, err := o.keep(d.toHeads(kp, d.cfg.NumKVHeads))
		if err != nil {
			return err
		}
		k, err = o.keep(b.FastRMSNorm(k, lw.kNormCtx, d.eps, s))
		if err != nil {
			return err
		}
		k, err = o.keep(b.FastRoPE(k, d.cfg.HeadDim, false, d.cfg.RopeTheta, 1.0, d.ctxLen, nil, s))
		if err != nil {
			return err
		}
		vp, err := o.keep(lw.vProjCtx.Forward(ctxIn, b, s))
		if err != nil {
			return err
		}
		v, err := o.keep(d.toHeads(vp, d.cfg.NumKVHeads))
		if err != nil {
			return err
		}
		if d.kCtx[i] == nil {
			d.kCtx[i] = b.RetainArray(k)
			d.vCtx[i] = b.RetainArray(v)
		} else {
			nk, err := o.keep(b.ConcatenateAxis([]tensor.Array{d.kCtx[i], k}, 2, s))
			if err != nil {
				return err
			}
			nv, err := o.keep(b.ConcatenateAxis([]tensor.Array{d.vCtx[i], v}, 2, s))
			if err != nil {
				return err
			}
			// Materialize before dropping the old context: the concatenation
			// is lazy and would otherwise hold the old buffers alive.
			if err := nk.Eval(); err != nil {
				return err
			}
			if err := nv.Eval(); err != nil {
				return err
			}
			o.own(d.kCtx[i])
			o.own(d.vCtx[i])
			d.kCtx[i], d.vCtx[i] = nk, nv
			// nk/nv are now owned by the head, not the scratch list.
			o.release(nk)
			o.release(nv)
		}
	}
	f, err := o.keep(d.mix(fused, len(d.w.layers), d.w.markov.dflareNorm))
	if err != nil {
		return err
	}
	f, err = o.keep(b.AsType(f, fused.Dtype(), s))
	if err != nil {
		return err
	}
	last, err := o.keep(b.Slice(f, []int{t - 1, 0}, []int{t, d.hidden}, []int{1, 1}, s))
	if err != nil {
		return err
	}
	fRow, err := b.Reshape(last, []int{1, d.hidden}, s)
	if err != nil {
		return err
	}
	if err := fRow.Eval(); err != nil {
		fRow.Free()
		return err
	}
	freeArr(d.fRnn)
	d.fRnn = fRow
	d.ctxLen += t
	return nil
}

// draftLayer runs one draft layer over the block. x is [block, H]; residual
// is the residual stream in x's dtype (nil on the first layer). Returns the
// layer output and the new residual, both owned by the caller.
func (d *dsparkHead) draftLayer(i int, x, residual tensor.Array, blockOffset int) (tensor.Array, tensor.Array, error) {
	b, s := d.b, d.s
	lw := d.w.layers[i]
	dt := x.Dtype()
	o := &owner{}
	defer o.done()
	cast := func(a tensor.Array, to tensor.Dtype) (tensor.Array, error) {
		return o.keep(b.AsType(a, to, s))
	}

	resB, err := d.sumF32(x, residual, dt, o)
	if err != nil {
		return nil, nil, err
	}
	normedIn, err := o.keep(b.FastRMSNorm(resB, lw.inputNorm, d.eps, s))
	if err != nil {
		return nil, nil, err
	}
	normedIn, err = cast(normedIn, dt)
	if err != nil {
		return nil, nil, err
	}

	qProj, err := o.keep(lw.qProj.Forward(normedIn, b, s))
	if err != nil {
		return nil, nil, err
	}
	q, err := o.keep(d.toHeads(qProj, d.cfg.NumAttentionHeads))
	if err != nil {
		return nil, nil, err
	}
	q, err = o.keep(b.FastRMSNorm(q, lw.qNorm, d.eps, s))
	if err != nil {
		return nil, nil, err
	}
	q, err = o.keep(b.FastRoPE(q, d.cfg.HeadDim, false, d.cfg.RopeTheta, 1.0, blockOffset, nil, s))
	if err != nil {
		return nil, nil, err
	}

	kProj, err := o.keep(lw.kProj.Forward(normedIn, b, s))
	if err != nil {
		return nil, nil, err
	}
	kBlk, err := o.keep(d.toHeads(kProj, d.cfg.NumKVHeads))
	if err != nil {
		return nil, nil, err
	}
	kBlk, err = o.keep(b.FastRMSNorm(kBlk, lw.kNorm, d.eps, s))
	if err != nil {
		return nil, nil, err
	}
	kBlk, err = o.keep(b.FastRoPE(kBlk, d.cfg.HeadDim, false, d.cfg.RopeTheta, 1.0, blockOffset, nil, s))
	if err != nil {
		return nil, nil, err
	}

	vProj, err := o.keep(lw.vProj.Forward(normedIn, b, s))
	if err != nil {
		return nil, nil, err
	}
	vBlk, err := o.keep(d.toHeads(vProj, d.cfg.NumKVHeads))
	if err != nil {
		return nil, nil, err
	}

	kCtx, vCtx := d.kCtx[i], d.vCtx[i]
	if lw.local && d.ctxLen > d.cfg.SlidingWindow {
		skip := d.ctxLen - d.cfg.SlidingWindow
		win := []int{1, d.cfg.NumKVHeads, d.ctxLen, d.cfg.HeadDim}
		kCtx, err = o.keep(b.Slice(kCtx, []int{0, 0, skip, 0}, win, []int{1, 1, 1, 1}, s))
		if err != nil {
			return nil, nil, err
		}
		vCtx, err = o.keep(b.Slice(vCtx, []int{0, 0, skip, 0}, win, []int{1, 1, 1, 1}, s))
		if err != nil {
			return nil, nil, err
		}
	}
	k, err := o.keep(b.ConcatenateAxis([]tensor.Array{kCtx, kBlk}, 2, s))
	if err != nil {
		return nil, nil, err
	}
	v, err := o.keep(b.ConcatenateAxis([]tensor.Array{vCtx, vBlk}, 2, s))
	if err != nil {
		return nil, nil, err
	}

	scale := float32(1.0 / math.Sqrt(float64(d.cfg.HeadDim)))
	out, err := o.keep(b.FastScaledDotProductAttention(q, k, v, scale, "", nil, nil, s))
	if err != nil {
		return nil, nil, err
	}
	out, err = o.keep(b.TransposeAxes(out, []int{0, 2, 1, 3}, s))
	if err != nil {
		return nil, nil, err
	}
	out, err = o.keep(b.Reshape(out, []int{out.Shape()[1] * out.Shape()[2] / d.cfg.NumAttentionHeads, d.cfg.NumAttentionHeads * d.cfg.HeadDim}, s))
	if err != nil {
		return nil, nil, err
	}
	attOut, err := o.keep(lw.oProj.Forward(out, b, s))
	if err != nil {
		return nil, nil, err
	}

	res2, err := d.sumF32(attOut, resB, dt, o)
	if err != nil {
		return nil, nil, err
	}
	normed2, err := o.keep(b.FastRMSNorm(res2, lw.postAttnNorm, d.eps, s))
	if err != nil {
		return nil, nil, err
	}
	normed2, err = cast(normed2, dt)
	if err != nil {
		return nil, nil, err
	}
	mlpOut, err := d.draftMLP(lw, normed2, o)
	if err != nil {
		return nil, nil, err
	}
	// The two results belong to the caller, not the scratch list.
	o.release(res2)
	o.release(mlpOut)
	return mlpOut, res2, nil
}

// sumF32 adds x and residual in fp32 and rounds to dt; with residual nil it
// just casts x. The sum itself is kept in the owner as fp32 (for the norm).
func (d *dsparkHead) sumF32(x, residual tensor.Array, dt tensor.Dtype, o *owner) (tensor.Array, error) {
	b, s := d.b, d.s
	xf, err := o.keep(b.AsType(x, tensor.Float32, s))
	if err != nil {
		return nil, err
	}
	sum := xf
	if residual != nil {
		rf, err := o.keep(b.AsType(residual, tensor.Float32, s))
		if err != nil {
			return nil, err
		}
		sum, err = o.keep(b.Add(xf, rf, s))
		if err != nil {
			return nil, err
		}
	}
	return o.keep(b.AsType(sum, dt, s))
}

// release drops an array from the scratch list so done leaves it alive.
func (o *owner) release(a tensor.Array) {
	o.arrs = removeOwned(o.arrs, a)
}

func removeOwned(arrs []tensor.Array, a tensor.Array) []tensor.Array {
	for i := len(arrs) - 1; i >= 0; i-- {
		if arrs[i] == a {
			return append(arrs[:i], arrs[i+1:]...)
		}
	}
	return arrs
}

func (d *dsparkHead) draftMLP(lw *dsparkLayerWeights, x tensor.Array, o *owner) (tensor.Array, error) {
	b, s := d.b, d.s
	gate, err := o.keep(lw.gateProj.Forward(x, b, s))
	if err != nil {
		return nil, err
	}
	up, err := o.keep(lw.upProj.Forward(x, b, s))
	if err != nil {
		return nil, err
	}
	// SwiGLU in fp32, then back to x's dtype for the down projection.
	gf, err := o.keep(b.AsType(gate, tensor.Float32, s))
	if err != nil {
		return nil, err
	}
	uf, err := o.keep(b.AsType(up, tensor.Float32, s))
	if err != nil {
		return nil, err
	}
	sig, err := o.keep(b.Sigmoid(gf, s))
	if err != nil {
		return nil, err
	}
	act, err := o.keep(b.Multiply(gf, sig, s))
	if err != nil {
		return nil, err
	}
	act, err = o.keep(b.Multiply(act, uf, s))
	if err != nil {
		return nil, err
	}
	actB, err := o.keep(b.AsType(act, x.Dtype(), s))
	if err != nil {
		return nil, err
	}
	return lw.downProj.Forward(actB, b, s)
}
