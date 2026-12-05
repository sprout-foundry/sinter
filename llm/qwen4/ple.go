//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// ngramHash holds the config-derived constants of one PLE layer's hash
// tables. Token ids are known on the host, so the hashing runs in Go and
// only the row gathers touch the GPU.
type ngramHash struct {
	ngram    int
	heads    int
	hpg      int
	mults    []uint64
	sizes    []int64
	eos      int64
	pleIndex int
}

const (
	hashGamma  uint64 = 0x9E3779B97F4A7C15
	hashM1     uint64 = 0xBF58476D1CE4E5B9
	hashM2     uint64 = 0x94D049BB133111EB
	hashPrime1        = 10007
)

func splitmix64(v uint64) uint64 {
	v += hashGamma
	v = (v ^ (v >> 30)) * hashM1
	v = (v ^ (v >> 27)) * hashM2
	return v ^ (v >> 31)
}

// nthPrimeAfter returns the count-th prime greater than start.
func nthPrimeAfter(start, count int) int64 {
	p := int64(start)
	for i := 0; i < count; {
		p++
		if isPrime(p) {
			i++
		}
	}
	return p
}

func isPrime(v int64) bool {
	if v < 2 {
		return false
	}
	if v%2 == 0 {
		return v == 2
	}
	for d := int64(3); d*d <= v; d += 2 {
		if v%d == 0 {
			return false
		}
	}
	return true
}

// ngramMultipliers returns the odd hash multipliers, each small enough that
// token * multiplier fits in a signed 64-bit integer.
func ngramMultipliers(vocabSize, ngram int, seed uint64) []uint64 {
	half := uint64(1)
	if vocabSize > 0 {
		if h := (math.MaxInt64 / uint64(vocabSize)) / 2; h > 1 {
			half = h
		}
	}
	mults := make([]uint64, ngram)
	for i := range mults {
		mults[i] = 2*(splitmix64(seed+hashGamma*uint64(i+1))%half) + 1
	}
	return mults
}

// newNgramHash builds the tables for the pleIndex-th PLE layer.
func newNgramHash(cfg *Config, pleIndex int) *ngramHash {
	heads := cfg.nGramHeads()
	h := &ngramHash{
		ngram:    cfg.NGramSize,
		heads:    heads,
		hpg:      cfg.HeadsPerNGram,
		mults:    ngramMultipliers(cfg.VocabSize, cfg.NGramSize, uint64(cfg.Seed+hashPrime1*pleIndex)),
		sizes:    make([]int64, heads),
		eos:      int64(cfg.eosTokenID()),
		pleIndex: pleIndex,
	}
	for i := range h.sizes {
		h.sizes[i] = nthPrimeAfter(cfg.NGramVocabSizeBase-1, pleIndex*heads+i+1)
	}
	return h
}

// rows hashes the n-grams ending at each of the len(ids) new tokens and
// returns one row index per (token, head), laid out [token][head].
//
// prev holds the ngram-1 tokens before ids (EOS where there are none). A
// token older than an EOS reads as EOS too.
func (h *ngramHash) rows(prev []int64, ids []int64) []int32 {
	n := h.ngram
	history := make([]int64, 0, len(prev)+len(ids))
	history = append(history, prev...)
	history = append(history, ids...)
	new := len(ids)
	// tok[s] is x[t-s] for each new position t.
	tok := make([][]int64, n)
	for s := 0; s < n; s++ {
		tok[s] = make([]int64, new)
		copy(tok[s], history[n-1-s:n-1-s+new])
	}
	for s := 2; s < n; s++ {
		for t := 0; t < new; t++ {
			if tok[s-1][t] == h.eos {
				tok[s][t] = h.eos
			}
		}
	}
	out := make([]int32, new*h.heads)
	for t := 0; t < new; t++ {
		// Step s holds the hash of the (s+1)-gram, and the heads of that
		// n-gram size read it modulo their own table sizes.
		mixed := uint64(tok[0][t]) * h.mults[0]
		for s := 1; s < n; s++ {
			mixed ^= uint64(tok[s][t]) * h.mults[s]
			lo := (s - 1) * h.hpg
			for i := 0; i < h.hpg; i++ {
				out[t*h.heads+lo+i] = int32(mixed % uint64(h.sizes[lo+i]))
			}
		}
	}
	return out
}

// pleLayer is the n-gram embedding module of one decoder layer.
//
//	emb   = concat_h table_h[hash_h(prev2, prev1, id)])   [B, S, ple_embed_dim]
//	key   = norm_key(key_proj(emb))                       [B, S, hc, d]
//	query = norm_query(hidden)                            [B, S, hc, d]
//	gate  = sqrt(|key . query| / sqrt(d)) * sign(.)       [B, S, hc, 1]
//	gated = sigmoid(gate) * value_proj(emb)               [B, S, hc*d]
//	out   = gated + silu(conv1d_dilated(norm_conv(gated)))
type pleLayer struct {
	tables    []*llm.Embedding // one per head, rows of nGramHeadDim
	keyProj   *llm.Linear
	valueProj *llm.Linear
	normKey   tensor.Array // [hc*d]
	normQuery tensor.Array
	normConv  tensor.Array
	conv1d    tensor.Array // [hc*d, k, 1]
	hash      *ngramHash

	hc, d, embedDim int
	convStateLen    int
	convDim         int
	// slot is the cache slot holding the n-gram context (State) and the
	// short-conv rows (ConvState).
	slot int
}

func newPLELayer(cfg *Config, pleIndex, slot int) *pleLayer {
	h := newNgramHash(cfg, pleIndex)
	return &pleLayer{
		tables:       make([]*llm.Embedding, h.heads),
		hc:           cfg.HCCount,
		d:            cfg.HiddenSize,
		embedDim:     cfg.PLEEmbedDim,
		convStateLen: (cfg.PLEConvKernelSize - 1) * cfg.NGramSize,
		convDim:      cfg.HCCount * cfg.HiddenSize,
		hash:         h,
		slot:         slot,
	}
}

func (p *pleLayer) loadWeights(ld *loader, name string) error {
	for h := range p.tables {
		emb, err := llm.LoadEmbedding(ld.sf, fmt.Sprintf("%s.ple_embedding.ngram_embedding.%d.weight", name, h), ld.b, ld.s, ld.quant)
		if err != nil {
			return fmt.Errorf("ngram_embedding %d: %w", h, err)
		}
		p.tables[h] = emb
	}
	keyProj, err := ld.linear(name + ".key_proj")
	if err != nil {
		return fmt.Errorf("ple key_proj: %w", err)
	}
	p.keyProj = keyProj
	valueProj, err := ld.linear(name + ".value_proj")
	if err != nil {
		return fmt.Errorf("ple value_proj: %w", err)
	}
	p.valueProj = valueProj
	for _, n := range []struct {
		name string
		dst  *tensor.Array
	}{{"norm_key", &p.normKey}, {"norm_query", &p.normQuery}, {"norm_conv", &p.normConv}} {
		if *n.dst, err = ld.norm(name + "." + n.name); err != nil {
			return fmt.Errorf("ple %s: %w", n.name, err)
		}
	}
	if p.conv1d, err = ld.plain(name + ".conv1d"); err != nil {
		return fmt.Errorf("ple conv1d: %w", err)
	}
	return nil
}

func (p *pleLayer) free() {
	for _, t := range p.tables {
		if t != nil {
			t.Free()
		}
	}
	for _, l := range []*llm.Linear{p.keyProj, p.valueProj} {
		if l != nil {
			l.Free()
		}
	}
	freeArr(p.normKey)
	freeArr(p.normQuery)
	freeArr(p.normConv)
	freeArr(p.conv1d)
}

// embedRows gathers the hash tables at rows [S, heads] into [B, S, heads*headDim].
func (p *pleLayer) embedRows(rows []int32, S int, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	parts := make([]tensor.Array, len(p.tables))
	idxData := make([]int32, 0, S)
	for hd, table := range p.tables {
		// One table: rows [S, heads] -> ids [1, S] of this head's column.
		idxData = idxData[:0]
		for t := 0; t < S; t++ {
			idxData = append(idxData, rows[t*len(p.tables)+hd])
		}
		idx, err := b.NewArrayFromInt32(idxData, []int{1, S})
		if err != nil {
			freeAll(parts[:hd])
			return nil, err
		}
		emb, err := table.Lookup(idx, b, s)
		idx.Free()
		if err != nil {
			freeAll(parts[:hd])
			return nil, fmt.Errorf("ple table %d: %w", hd, err)
		}
		// Lookup keeps the index array's shape: [1, S, 1, headDim]. Drop the
		// singleton so the heads concatenate into [1, S, heads*headDim].
		squeezed, err := b.SqueezeAxis(emb, 2, s)
		emb.Free()
		if err != nil {
			freeAll(parts[:hd])
			return nil, fmt.Errorf("ple table %d: %w", hd, err)
		}
		parts[hd] = squeezed
	}
	emb, err := b.ConcatenateAxis(parts, 2, s)
	freeAll(parts)
	if err != nil {
		return nil, err
	}
	return emb, nil
}

// forward returns hidden + ple(ids, hidden): the gated value path plus the
// dilated short convolution. ids are the new tokens of this pass; the n-gram
// context and conv rows live in the cache slot.

func (p *pleLayer) forward(hidden tensor.Array, ids []int64, cache *llm.KVCache, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	shape := hidden.Shape()
	B, S := shape[0], shape[1]
	h := p.hash

	var prev []int64
	var convState tensor.Array
	if cache != nil {
		state, cs, err := cache.GetState(p.slot)
		if err != nil {
			return nil, err
		}
		if state != nil {
			prev, err = tokenIDs(state)
			if err != nil {
				return nil, fmt.Errorf("ple n-gram context: %w", err)
			}
		}
		convState = cs
	}
	if len(prev) != h.ngram-1 {
		prev = make([]int64, h.ngram-1)
		for i := range prev {
			prev[i] = h.eos
		}
	}

	rows := h.rows(prev, ids)
	emb, err := p.embedRows(rows, S, b, s)
	if err != nil {
		return nil, err
	}
	defer emb.Free()

	keyRaw, err := p.keyProj.Forward(emb, b, s)
	if err != nil {
		return nil, fmt.Errorf("ple key_proj: %w", err)
	}
	defer keyRaw.Free()
	value, err := p.valueProj.Forward(emb, b, s)
	if err != nil {
		return nil, fmt.Errorf("ple value_proj: %w", err)
	}
	defer value.Free()

	key, err := groupedRMSNorm(keyRaw, p.normKey, p.d, 1e-6, b, s)
	if err != nil {
		return nil, err
	}
	defer key.Free()
	query, err := groupedRMSNorm(hidden, p.normQuery, p.d, 1e-6, b, s)
	if err != nil {
		return nil, err
	}
	defer query.Free()

	streamShape := []int{B, S, p.hc, p.d}
	keyS, err := b.Reshape(key, streamShape, s)
	if err != nil {
		return nil, err
	}
	defer keyS.Free()
	queryS, err := b.Reshape(query, streamShape, s)
	if err != nil {
		return nil, err
	}
	defer queryS.Free()
	dot, err := b.Multiply(keyS, queryS, s)
	if err != nil {
		return nil, err
	}
	defer dot.Free()
	// gate = (key . query) / sqrt(d), kept as [B, S, hc, 1].
	gate, err := b.Sum(dot, []int{3}, true, s)
	if err != nil {
		return nil, err
	}
	defer gate.Free()
	gate, err = divScalar(b, s, gate, float32(math.Sqrt(float64(p.d))))
	if err != nil {
		return nil, err
	}
	defer gate.Free()

	gateSig, err := sqrtSignSigmoid(gate, b, s)
	if err != nil {
		return nil, err
	}
	defer gateSig.Free()

	// gated = sigmoid(gate) * value, broadcast over streams: [B, S, hc, d].
	valueS, err := b.Reshape(value, []int{B, S, 1, p.d}, s)
	if err != nil {
		return nil, err
	}
	defer valueS.Free()
	gatedS, err := b.Multiply(gateSig, valueS, s)
	if err != nil {
		return nil, err
	}
	defer gatedS.Free()
	gated, err := b.Reshape(gatedS, []int{B, S, p.convDim}, s)
	if err != nil {
		return nil, err
	}
	defer gated.Free()

	normed, err := groupedRMSNorm(gated, p.normConv, p.d, 1e-6, b, s)
	if err != nil {
		return nil, err
	}
	defer normed.Free()

	convIn, err := concatHistory(b, s, convState, normed, B, S, p.convStateLen, p.convDim)
	if err != nil {
		return nil, err
	}
	defer convIn.Free()
	convOut, err := b.Conv1D(convIn, p.conv1d, 1, 0, h.ngram, p.convDim, s)
	if err != nil {
		return nil, fmt.Errorf("ple conv1d: %w", err)
	}
	defer convOut.Free()
	convAct, err := llm.SiLU(convOut, b, s)
	if err != nil {
		return nil, err
	}
	defer convAct.Free()

	if cache != nil {
		tail, terr := tailRows(b, s, convIn, B, p.convStateLen, p.convDim)
		if terr != nil {
			return nil, terr
		}
		ctx, cerr := contextArray(b, h, history(prev, ids))
		if cerr != nil {
			tail.Free()
			return nil, cerr
		}
		if err := cache.StoreState(p.slot, ctx, tail); err != nil {
			ctx.Free()
			tail.Free()
			return nil, err
		}
	}
	convGated, err := b.Add(gated, convAct, s)
	if err != nil {
		return nil, err
	}
	defer convGated.Free()
	return b.Add(hidden, convGated, s)
}

// history returns the last ngram-1 tokens of prev followed by ids.
func history(prev, ids []int64) []int64 {
	all := append(append([]int64{}, prev...), ids...)
	n := len(prev)
	if len(all) >= n {
		return all[len(all)-n:]
	}
	return all
}

// contextArray packs the n-gram context as a [1, n] int64 cache array.
func contextArray(b tensor.Backend, h *ngramHash, ctx []int64) (tensor.Array, error) {
	if len(ctx) < h.ngram-1 {
		pad := make([]int64, h.ngram-1-len(ctx))
		for i := range pad {
			pad[i] = h.eos
		}
		ctx = append(pad, ctx...)
	}
	return b.NewArrayFromInt64(ctx, []int{1, h.ngram - 1})
}

// tokenIDs reads a small integer array on the host.
func tokenIDs(a tensor.Array) ([]int64, error) {
	switch a.Dtype() {
	case tensor.Int64:
		return a.Int64Data()
	case tensor.Int32:
		raw, err := a.RawBytes()
		if err != nil {
			return nil, err
		}
		out := make([]int64, len(raw)/4)
		for i := range out {
			out[i] = int64(int32(uint32(raw[i*4]) | uint32(raw[i*4+1])<<8 | uint32(raw[i*4+2])<<16 | uint32(raw[i*4+3])<<24))
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported token dtype %d", a.Dtype())
	}
}

// sqrtSignSigmoid returns sigmoid(g / sqrt(max(|g|, 1e-6))), the PLE gate:
// sqrt(|g|) * sign(g) outside the clamp.
func sqrtSignSigmoid(gate tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	abs, err := b.Abs(gate, s)
	if err != nil {
		return nil, err
	}
	defer abs.Free()
	clamp, err := b.NewArrayFromFloat32([]float32{1e-6}, []int{1})
	if err != nil {
		return nil, err
	}
	defer clamp.Free()
	clampCast, err := b.AsType(clamp, abs.Dtype(), s)
	if err != nil {
		return nil, err
	}
	defer clampCast.Free()
	clamped, err := b.Maximum(abs, clampCast, s)
	if err != nil {
		return nil, err
	}
	defer clamped.Free()
	root, err := b.Sqrt(clamped, s)
	if err != nil {
		return nil, err
	}
	defer root.Free()
	signed, err := b.Divide(gate, root, s)
	if err != nil {
		return nil, err
	}
	defer signed.Free()
	return b.Sigmoid(signed, s)
}
