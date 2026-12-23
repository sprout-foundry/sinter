//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package llm

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"os"

	"github.com/sprout-foundry/sinter/tensor"
)

// KVCache stores key and value tensors across decode steps so that each
// token only requires computing attention against cached keys/values rather
// than recomputing the entire sequence.
//
// The cache has one entry per layer. Each entry is [1, num_kv_heads, seq, head_dim].
// On prefill, the full sequence's K/V are stored. On each decode step, the new
// token's K/V are concatenated to the cache.
//
// Memory: at seq=2048, each layer stores 2 tensors of
// [1, 8, 2048, 128] * 4 bytes (fp32) = 16 MB. For 28 layers: ~900 MB.
// With fp16 (future): ~450 MB.
type KVCache struct {
	layers      []*KVCacheLayer
	initialized []bool
	stream      tensor.Stream
	backend     tensor.Backend

	// lastHidden is the [1,1,H] hidden state at the last position the cache
	// was populated for. It is what makes an exact prompt cache hit cheap:
	// the recurrent state cannot be rewound to re-derive that position, but
	// the hidden state it produced is only a few KB, so keeping it lets a
	// hit skip the prefill and run just the final norm plus vocab head.
	// nil when the architecture does not record it.
	lastHidden tensor.Array

	// pending collects arrays queued by StoreState/AppendWindow for the next
	// FlushPending call. Batching these into one AsyncEvalBatch call instead
	// of dispatching each individually cuts 32 per-token dispatch calls
	// (one per layer) down to 1 — see FlushPending.
	pending []tensor.Array
}

// KVCacheLayer holds the cached K and V for a single transformer layer.
// For hybrid linear-attention layers (Qwen3.5 DeltaNet), K/V are nil and
// State/ConvState hold the fixed-size recurrent state instead.
type KVCacheLayer struct {
	K tensor.Array // [1, num_kv_heads, cached_len, head_dim] — full attention
	V tensor.Array // [1, num_kv_heads, cached_len, head_dim] — full attention

	// DeltaNet (linear attention) state. State is [B, Hv, Dv, Dk] (the
	// recurrent key/value memory); ConvState is [B, conv_kernel-1, conv_dim]
	// (the trailing conv input rows). Both are fixed-size — they do NOT grow
	// with sequence length.
	State     tensor.Array
	ConvState tensor.Array

	// capacity/used implement geometric growth for AppendWindow. K and V are
	// allocated with room for `capacity` positions, of which the first `used`
	// hold real data. capacity == 0 means the layer is still in exact-length
	// mode (K/V sized exactly to the sequence), which is how prefill leaves it.
	capacity int
	used     int

	// offset is the absolute position of K/V's first row. It is zero unless
	// TrimFront dropped older positions, which a sliding-window layer never
	// attends to again.
	offset int
}

// NewKVCache creates a cache for the given number of layers.
func NewKVCache(numLayers int, s tensor.Stream, backend tensor.Backend) *KVCache {
	return &KVCache{
		layers:      make([]*KVCacheLayer, numLayers),
		initialized: make([]bool, numLayers),
		stream:      s,
		backend:     backend,
	}
}

// SetBackend sets the backend used for tensor operations in the cache.
func (c *KVCache) SetBackend(b tensor.Backend) {
	c.backend = b
}

// FlushPending dispatches every array queued by StoreState/AppendWindow
// since the last call in a single batched AsyncEvalBatch, instead of each
// one paying its own dispatch cost individually. Callers must call this
// once after each full layer loop (both prefill's per-chunk loop and
// decode's per-token loop) — arrays queued here are not evaluated any other
// way, so skipping this leaves them purely lazy and their un-evaluated
// graphs accumulate unboundedly across steps.
func (c *KVCache) FlushPending() error {
	if len(c.pending) == 0 {
		return nil
	}
	err := c.backend.AsyncEvalBatch(c.pending)
	c.pending = c.pending[:0]
	return err
}

// SetLastHidden records the [1,1,H] hidden state at the last populated
// position. The cache takes ownership; a previous value is freed. Pass nil
// to clear it.
func (c *KVCache) SetLastHidden(h tensor.Array) {
	if c.lastHidden == h {
		return
	}
	if c.lastHidden != nil {
		c.lastHidden.Free()
	}
	c.lastHidden = h
}

// LastHidden returns the recorded hidden state, or nil if none was set. The
// cache retains ownership — copy it to outlive the cache.
func (c *KVCache) LastHidden() tensor.Array { return c.lastHidden }

// IsInitialized reports whether a layer's cache has been populated.
func (c *KVCache) IsInitialized(layerIdx int) bool {
	if layerIdx < 0 || layerIdx >= len(c.initialized) {
		return false
	}
	return c.initialized[layerIdx]
}

// Store writes the initial K/V tensors for a layer during prefill. The cache
// takes ownership of the arrays — do not Free them after calling Store.
func (c *KVCache) Store(layerIdx int, k, v tensor.Array) error {
	if layerIdx < 0 || layerIdx >= len(c.layers) {
		return fmt.Errorf("kv_cache: layer index %d out of range [0, %d)", layerIdx, len(c.layers))
	}
	// Materialize before storing: a later chunk's attention reads these back
	// as inputs, so an unevaluated k/v here becomes a dependency every
	// subsequent chunk's graph carries until something forces evaluation —
	// compounding across chunks the same way an un-evaluated layer chain did
	// (see the eval call in qwen35's prefillInternalChunk).
	if err := k.Eval(); err != nil {
		return fmt.Errorf("kv_cache: eval stored K: %w", err)
	}
	if err := v.Eval(); err != nil {
		return fmt.Errorf("kv_cache: eval stored V: %w", err)
	}
	// Replace only K/V: a looped decoder's visit may already hold conv state
	// for this slot, and dropping it would silently lose the window.
	l := c.layers[layerIdx]
	if l == nil {
		l = &KVCacheLayer{}
		c.layers[layerIdx] = l
	}
	if l.K != nil {
		l.K.Free()
	}
	if l.V != nil {
		l.V.Free()
	}
	l.K, l.V = k, v
	c.initialized[layerIdx] = true
	return nil
}

// Append concatenates new K/V (single token) to the cache for a layer.
// newK and newV must be [1, num_kv_heads, 1, head_dim]. The cache frees
// the old arrays and stores the concatenated result.
func (c *KVCache) Append(layerIdx int, newK, newV tensor.Array) error {
	if layerIdx < 0 || layerIdx >= len(c.layers) {
		return fmt.Errorf("kv_cache: layer index %d out of range", layerIdx)
	}

	cached := c.layers[layerIdx]
	if cached == nil {
		// First entry — store directly
		c.layers[layerIdx] = &KVCacheLayer{K: newK, V: newV}
		c.initialized[layerIdx] = true
		return nil
	}
	defer newK.Free()
	defer newV.Free()

	// Concatenate along the sequence axis (axis=2)
	concatK, err := c.backend.ConcatenateAxis([]tensor.Array{cached.K, newK}, 2, c.stream)
	if err != nil {
		return fmt.Errorf("kv_cache: concat K: %w", err)
	}
	concatV, err := c.backend.ConcatenateAxis([]tensor.Array{cached.V, newV}, 2, c.stream)
	if err != nil {
		concatK.Free()
		return fmt.Errorf("kv_cache: concat V: %w", err)
	}

	cached.K.Free()
	cached.V.Free()
	cached.K = concatK
	cached.V = concatV
	return nil
}

// Get returns the cached K/V for a layer, or nil if not cached.
func (c *KVCache) Get(layerIdx int) (*KVCacheLayer, error) {
	if layerIdx < 0 || layerIdx >= len(c.layers) {
		return nil, fmt.Errorf("kv_cache: layer index %d out of range", layerIdx)
	}
	return c.layers[layerIdx], nil
}

// StoreState writes the fixed-size DeltaNet recurrent state for a layer.
// The cache takes ownership of the arrays.
func (c *KVCache) StoreState(layerIdx int, state, convState tensor.Array) error {
	if layerIdx < 0 || layerIdx >= len(c.layers) {
		return fmt.Errorf("kv_cache: layer index %d out of range", layerIdx)
	}
	// Same reasoning as Store/AppendWindow: a later chunk's DeltaNet forward
	// reads this state back as its recurrence's starting point, so leaving
	// it fully lazy carries this chunk's whole computation forward
	// uncomputed. Queued for FlushPending rather than dispatched here
	// directly: this is called once per DeltaNet layer on every single
	// decode step (24 of 32 layers), and profiling showed AsyncEval's own
	// per-call graph-walk/encode cost — not GPU wait — dominates decode
	// time when paid 32 separate times per token. Batching all layers'
	// updates into one AsyncEvalBatch call (via FlushPending, called once
	// after the full layer loop) amortizes that cost instead of 32x-ing it.
	// Callers (e.g. LFM2's shortConv) may pass a nil state or convState.
	if state != nil {
		c.pending = append(c.pending, state)
	}
	if convState != nil {
		c.pending = append(c.pending, convState)
	}
	if c.layers[layerIdx] != nil {
		l := c.layers[layerIdx]
		if l.State != nil {
			l.State.Free()
		}
		if l.ConvState != nil {
			l.ConvState.Free()
		}
		if l.K != nil {
			l.K.Free()
		}
		if l.V != nil {
			l.V.Free()
		}
	}
	c.layers[layerIdx] = &KVCacheLayer{State: state, ConvState: convState}
	c.initialized[layerIdx] = true
	return nil
}

// SetConvState replaces a layer's convolution state without disturbing the
// K/V already stored for that layer. StoreState is for layers whose whole
// state is recurrent (DeltaNet); this is for layers that keep both attention
// K/V and short-convolution state, such as a looped decoder's visits.
func (c *KVCache) SetConvState(layerIdx int, state, convState tensor.Array) error {
	if layerIdx < 0 || layerIdx >= len(c.layers) {
		return fmt.Errorf("kv_cache: layer index %d out of range", layerIdx)
	}
	if state != nil {
		c.pending = append(c.pending, state)
	}
	if convState != nil {
		c.pending = append(c.pending, convState)
	}
	l := c.layers[layerIdx]
	if l == nil {
		l = &KVCacheLayer{}
		c.layers[layerIdx] = l
	}
	if l.State != nil {
		l.State.Free()
	}
	if l.ConvState != nil {
		l.ConvState.Free()
	}
	l.State = state
	l.ConvState = convState
	return nil
}

// GetState returns the fixed-size DeltaNet recurrent state for a layer.
// Returns nil, nil if the layer is not initialized.
func (c *KVCache) GetState(layerIdx int) (tensor.Array, tensor.Array, error) {
	if layerIdx < 0 || layerIdx >= len(c.layers) {
		return nil, nil, fmt.Errorf("kv_cache: layer index %d out of range", layerIdx)
	}
	l := c.layers[layerIdx]
	if l == nil {
		return nil, nil, nil
	}
	return l.State, l.ConvState, nil
}

// CachedLen returns the number of cached tokens, or 0 if empty.
// For layers grown by AppendWindow, K/V are over-allocated, so the valid
// length is `used` rather than the sequence dimension of the buffer.
func (c *KVCache) CachedLen() int {
	if len(c.layers) == 0 || c.layers[0] == nil {
		return 0
	}
	l := c.layers[0]
	if l.K == nil {
		return 0
	}
	return l.offset + l.stored()
}

// SeqLen returns the absolute length of the sequence the attention layers
// hold, or 0 when none has K/V yet. Unlike CachedLen it skips layers that
// carry only recurrent state, which come first in hybrid models.
func (c *KVCache) SeqLen() int {
	for _, l := range c.layers {
		if l != nil && l.K != nil {
			return l.offset + l.stored()
		}
	}
	return 0
}

// stored returns how many positions a layer's K/V hold.
func (l *KVCacheLayer) stored() int {
	if l.capacity > 0 {
		return l.used
	}
	shape := l.K.Shape()
	if len(shape) < 3 {
		return 0
	}
	return shape[2]
}

// Offset returns the absolute position of a layer's first stored K/V row.
func (c *KVCache) Offset(layerIdx int) int {
	if layerIdx < 0 || layerIdx >= len(c.layers) || c.layers[layerIdx] == nil {
		return 0
	}
	return c.layers[layerIdx].offset
}

// TrimFront drops all but a layer's last keep positions, for layers that
// attend through a sliding window and so never read older keys again. The
// kept rows are copied into a buffer of their own: a view would keep the
// whole old buffer alive.
func (c *KVCache) TrimFront(layerIdx, keep int) error {
	if layerIdx < 0 || layerIdx >= len(c.layers) {
		return fmt.Errorf("kv_cache: layer index %d out of range", layerIdx)
	}
	l := c.layers[layerIdx]
	if l == nil || l.K == nil {
		return nil
	}
	n := l.stored()
	if keep < 0 || n <= keep {
		return nil
	}
	compact := func(a tensor.Array) (tensor.Array, error) {
		shape := a.Shape()
		part, err := c.backend.Slice(a, []int{0, 0, n - keep, 0}, []int{shape[0], shape[1], n, shape[3]}, []int{1, 1, 1, 1}, c.stream)
		if err != nil {
			return nil, err
		}
		defer part.Free()
		dst, err := c.backend.Zeros([]int{shape[0], shape[1], keep, shape[3]}, a.Dtype(), c.stream)
		if err != nil {
			return nil, err
		}
		defer dst.Free()
		return c.backend.SliceUpdate(dst, part, []int{0, 0, 0, 0}, []int{shape[0], shape[1], keep, shape[3]}, c.stream)
	}
	k, err := compact(l.K)
	if err != nil {
		return fmt.Errorf("kv_cache: trim K: %w", err)
	}
	v, err := compact(l.V)
	if err != nil {
		k.Free()
		return fmt.Errorf("kv_cache: trim V: %w", err)
	}
	// The arrays being replaced may be queued for FlushPending; the copies
	// depend on them, so evaluating the copies covers them.
	kept := c.pending[:0]
	for _, a := range c.pending {
		if a != l.K && a != l.V {
			kept = append(kept, a)
		}
	}
	c.pending = append(kept, k, v)
	l.K.Free()
	l.V.Free()
	l.K, l.V = k, v
	l.offset += n - keep
	l.used, l.capacity = keep, keep
	return nil
}

// SnapshotPrefix returns a new KVCache whose arrays are retained copies of
// this cache's current arrays (same MLX buffers, refcount bumped). The
// returned cache is independent — decoding into this cache will not disturb
// the original. The original still owns its arrays; free the snapshot when
// done. Used by prefix caching to keep a prompt-only snapshot alive while
// the working cache continues decoding.
//
// Retaining is only safe while the snapshot lives no longer than the arrays
// it points at. A snapshot kept across other forwards must use
// SnapshotPrefixCopy: on GGML, retained arrays share a buffer that the
// working cache's next forward recycles back into the pool.
func (c *KVCache) SnapshotPrefix() *KVCache {
	snap := &KVCache{
		layers:      make([]*KVCacheLayer, len(c.layers)),
		initialized: make([]bool, len(c.initialized)),
		stream:      c.stream,
		backend:     c.backend,
	}
	for i, l := range c.layers {
		if l == nil {
			continue
		}
		cp := &KVCacheLayer{}
		if l.K != nil {
			cp.K = c.backend.RetainArray(l.K)
		}
		if l.V != nil {
			cp.V = c.backend.RetainArray(l.V)
		}
		if l.State != nil {
			cp.State = c.backend.RetainArray(l.State)
		}
		if l.ConvState != nil {
			cp.ConvState = c.backend.RetainArray(l.ConvState)
		}
		// Carry the window bookkeeping: the retained buffers may be
		// over-allocated, so used/capacity are what distinguish real tokens
		// from padding.
		cp.capacity = l.capacity
		cp.used = l.used
		cp.offset = l.offset
		snap.layers[i] = cp
		snap.initialized[i] = c.initialized[i]
	}
	return snap
}

// SnapshotForSlot returns a snapshot that stays valid across later forwards
// on the working cache. MLX arrays are immutable values — an op never writes
// into a buffer another handle still references — so retaining is enough
// there and skips SnapshotPrefixCopy's read-back through host memory. Other
// backends recycle buffers and need the copy; SINTER_SNAPSHOT_COPY=1 forces
// it on MLX too.
func (c *KVCache) SnapshotForSlot() (*KVCache, error) {
	if c.backend == nil || c.backend.Name() != "metal" || os.Getenv("SINTER_SNAPSHOT_COPY") == "1" {
		return c.SnapshotPrefixCopy()
	}
	snap := c.SnapshotPrefix()
	if c.lastHidden != nil {
		snap.lastHidden = c.backend.RetainArray(c.lastHidden)
	}
	return snap, nil
}

// SnapshotPrefixCopy returns a new KVCache holding its own copies of this
// cache's arrays. Unlike SnapshotPrefix the result shares no storage with the
// working cache, so it survives any number of later forwards and can be
// spilled to disk.
//
// This is what prefix slots use. The copy is a read-back and rebuild rather
// than a backend clone op, because the buffers a retained wrapper points at
// are recycled by the next forward on GGML — the same reason SaveToDisk
// reads through RawBytes.
func (c *KVCache) SnapshotPrefixCopy() (*KVCache, error) {
	snap := &KVCache{
		layers:      make([]*KVCacheLayer, len(c.layers)),
		initialized: make([]bool, len(c.initialized)),
		stream:      c.stream,
		backend:     c.backend,
	}
	copyOf := func(a tensor.Array) (tensor.Array, error) {
		if a == nil {
			return nil, nil
		}
		raw, err := a.RawBytes()
		if err != nil {
			return nil, fmt.Errorf("kv_cache: snapshot read: %w", err)
		}
		return c.backend.NewArrayFromBytes(raw, a.Shape(), a.Dtype())
	}
	for i, l := range c.layers {
		if l == nil {
			continue
		}
		cp := &KVCacheLayer{capacity: l.capacity, used: l.used, offset: l.offset}
		var err error
		if cp.K, err = copyOf(l.K); err != nil {
			snap.Free()
			return nil, err
		}
		if cp.V, err = copyOf(l.V); err != nil {
			snap.Free()
			return nil, err
		}
		if cp.State, err = copyOf(l.State); err != nil {
			snap.Free()
			return nil, err
		}
		if cp.ConvState, err = copyOf(l.ConvState); err != nil {
			snap.Free()
			return nil, err
		}
		snap.layers[i] = cp
		snap.initialized[i] = c.initialized[i]
	}
	if c.lastHidden != nil {
		h, err := copyOf(c.lastHidden)
		if err != nil {
			snap.Free()
			return nil, err
		}
		snap.lastHidden = h
	}
	return snap, nil
}

// RestorePrefix copies the retained prefix arrays from snap into this cache,
// replacing whatever this cache held. The cache takes ownership (Free on
// replace). snap is not modified.
func (c *KVCache) RestorePrefix(snap *KVCache) error {
	if len(snap.layers) != len(c.layers) {
		return fmt.Errorf("kv_cache: prefix layers %d != cache layers %d", len(snap.layers), len(c.layers))
	}
	for i, l := range snap.layers {
		if l == nil {
			c.layers[i] = nil
			c.initialized[i] = false
			continue
		}
		if c.layers[i] != nil {
			cl := c.layers[i]
			if cl.K != nil {
				cl.K.Free()
			}
			if cl.V != nil {
				cl.V.Free()
			}
			if cl.State != nil {
				cl.State.Free()
			}
			if cl.ConvState != nil {
				cl.ConvState.Free()
			}
		}
		cp := &KVCacheLayer{}
		if l.K != nil {
			cp.K = c.backend.RetainArray(l.K)
		}
		if l.V != nil {
			cp.V = c.backend.RetainArray(l.V)
		}
		if l.State != nil {
			cp.State = c.backend.RetainArray(l.State)
		}
		if l.ConvState != nil {
			cp.ConvState = c.backend.RetainArray(l.ConvState)
		}
		cp.capacity = l.capacity
		cp.used = l.used
		cp.offset = l.offset
		c.layers[i] = cp
		c.initialized[i] = snap.initialized[i]
	}
	if snap.lastHidden != nil {
		c.SetLastHidden(c.backend.RetainArray(snap.lastHidden))
	} else {
		c.SetLastHidden(nil)
	}
	return nil
}

// Free releases all arrays held by the cache.
func (c *KVCache) Free() {
	for _, layer := range c.layers {
		if layer != nil {
			if layer.K != nil {
				layer.K.Free()
			}
			if layer.V != nil {
				layer.V.Free()
			}
			if layer.State != nil {
				layer.State.Free()
			}
			if layer.ConvState != nil {
				layer.ConvState.Free()
			}
		}
	}
	if c.lastHidden != nil {
		c.lastHidden.Free()
		c.lastHidden = nil
	}
}

// kvGrowStep is how many positions AppendWindow adds when the buffer fills.
// Growth is the only O(seq) copy; per-token appends write a single position.
const kvGrowStep = 256

// AppendWindow appends one or more positions of K/V and returns the populated
// prefix. Unlike Append, which concatenates (and therefore copies the whole
// cache every call), this writes into a geometrically grown buffer, so
// per-token decode cost is independent of sequence length.
//
// newK/newV are [1, num_kv_heads, n, head_dim] and are consumed. n > 1 occurs
// when prefill is chunked. The returned arrays are caller-owned.
func (c *KVCache) AppendWindow(layerIdx int, newK, newV tensor.Array) (tensor.Array, tensor.Array, error) {
	if layerIdx < 0 || layerIdx >= len(c.layers) {
		return nil, nil, fmt.Errorf("kv_cache: layer index %d out of range", layerIdx)
	}
	l := c.layers[layerIdx]
	if l == nil || l.K == nil {
		c.layers[layerIdx] = &KVCacheLayer{K: newK, V: newV}
		c.initialized[layerIdx] = true
		shape := newK.Shape()
		c.layers[layerIdx].used = shape[2]
		c.layers[layerIdx].capacity = shape[2]
		return newK, newV, nil
	}
	defer newK.Free()
	defer newV.Free()

	// Adopt the prefill-shaped arrays as the initial buffer.
	if l.capacity == 0 {
		l.used = l.K.Shape()[2]
		l.capacity = l.used
	}

	n := newK.Shape()[2]
	if l.used+n > l.capacity {
		if err := c.growLayer(l, newK.Shape(), newK.Dtype(), l.used+n-l.capacity); err != nil {
			return nil, nil, err
		}
	}

	shape := l.K.Shape()
	start := []int{0, 0, l.used, 0}
	stop := []int{shape[0], shape[1], l.used + n, shape[3]}

	updK, err := c.backend.SliceUpdate(l.K, newK, start, stop, c.stream)
	if err != nil {
		return nil, nil, fmt.Errorf("kv_cache: slice update K: %w", err)
	}
	updV, err := c.backend.SliceUpdate(l.V, newV, start, stop, c.stream)
	if err != nil {
		updK.Free()
		return nil, nil, fmt.Errorf("kv_cache: slice update V: %w", err)
	}
	// Queued for FlushPending rather than dispatched here directly — see
	// StoreState's comment. Queuing doesn't stop updK/updV from also being
	// consumed immediately downstream (this token's attention chains onto
	// the same array handle); it just ensures the buffer gets dispatched
	// once, batched with the rest of this step's layers, instead of leaving
	// it fully lazy (a subsequent chunk's SliceUpdate reads this buffer back
	// as its base, so an undispatched buffer here is a dependency every
	// later chunk's graph carries forward uncomputed).
	c.pending = append(c.pending, updK, updV)
	l.K.Free()
	l.V.Free()
	l.K = updK
	l.V = updV
	l.used += n

	return c.window(l)
}

// window returns the populated prefix of a layer's buffers. The results are
// always caller-owned (retained when the buffer happens to be exactly full),
// so callers can unconditionally Free them.
func (c *KVCache) window(l *KVCacheLayer) (tensor.Array, tensor.Array, error) {
	if l.used == l.capacity {
		return c.backend.RetainArray(l.K), c.backend.RetainArray(l.V), nil
	}
	shape := l.K.Shape()
	start := []int{0, 0, 0, 0}
	stop := []int{shape[0], shape[1], l.used, shape[3]}
	strides := []int{1, 1, 1, 1}
	kv, err := c.backend.Slice(l.K, start, stop, strides, c.stream)
	if err != nil {
		return nil, nil, fmt.Errorf("kv_cache: window K: %w", err)
	}
	vv, err := c.backend.Slice(l.V, start, stop, strides, c.stream)
	if err != nil {
		kv.Free()
		return nil, nil, fmt.Errorf("kv_cache: window V: %w", err)
	}
	return kv, vv, nil
}

// growLayer extends a layer's K/V buffers by at least `need` positions,
// rounded up to kvGrowStep so that growth is amortized across many tokens.
func (c *KVCache) growLayer(l *KVCacheLayer, tokShape []int, dt tensor.Dtype, need int) error {
	grow := kvGrowStep
	if need > grow {
		grow = ((need + kvGrowStep - 1) / kvGrowStep) * kvGrowStep
	}
	padShape := []int{tokShape[0], tokShape[1], grow, tokShape[3]}
	padK, err := c.backend.Zeros(padShape, dt, c.stream)
	if err != nil {
		return fmt.Errorf("kv_cache: grow alloc: %w", err)
	}
	defer padK.Free()

	grownK, err := c.backend.ConcatenateAxis([]tensor.Array{l.K, padK}, 2, c.stream)
	if err != nil {
		return fmt.Errorf("kv_cache: grow K: %w", err)
	}
	grownV, err := c.backend.ConcatenateAxis([]tensor.Array{l.V, padK}, 2, c.stream)
	if err != nil {
		grownK.Free()
		return fmt.Errorf("kv_cache: grow V: %w", err)
	}
	l.K.Free()
	l.V.Free()
	l.K = grownK
	l.V = grownV
	l.capacity += grow
	return nil
}

// kvSpillMagic tags spilled-cache files so a mismatched/corrupted file is
// detected and rejected instead of misread.
var kvSpillMagic = [4]byte{'S', 'P', 'K', 'V'}

// kvSpillVersion 2 added the trailing last-hidden record. Version 1 files
// are rejected rather than read with the wrong layout.
// kvSpillVersion 3 adds each layer's offset; version 2 files read as
// offset 0.
const kvSpillVersion = uint32(3)

// SaveToDisk serializes the cache's raw arrays to path (created or
// truncated). Used to spill an inactive conversation's KV cache out of GPU
// memory without losing it — see Model's prefix-slot spill/restore. Does
// not modify or free c's arrays.
func (c *KVCache) SaveToDisk(path string) (err error) {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("kv_cache: create %s: %w", path, err)
	}
	defer func() {
		if cerr := f.Close(); err == nil {
			err = cerr
		}
	}()
	return c.WriteSpill(f)
}

// WriteSpill serializes the cache's raw arrays to out in the spill format. It
// is what SaveToDisk writes to a file, exposed separately so a caller can
// embed the payload inside its own container (see prefix_store.go). Does
// not modify or free c's arrays.
func (c *KVCache) WriteSpill(out io.Writer) error {
	w := bufio.NewWriter(out)
	if _, err := w.Write(kvSpillMagic[:]); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, kvSpillVersion); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, uint32(len(c.layers))); err != nil {
		return err
	}
	for i, l := range c.layers {
		init := i < len(c.initialized) && c.initialized[i] && l != nil
		if err := binary.Write(w, binary.LittleEndian, init); err != nil {
			return err
		}
		if !init {
			continue
		}
		hasKV := l.K != nil && l.V != nil
		hasState := l.State != nil && l.ConvState != nil
		if err := binary.Write(w, binary.LittleEndian, hasKV); err != nil {
			return err
		}
		if err := binary.Write(w, binary.LittleEndian, hasState); err != nil {
			return err
		}
		if err := binary.Write(w, binary.LittleEndian, int32(l.capacity)); err != nil {
			return err
		}
		if err := binary.Write(w, binary.LittleEndian, int32(l.used)); err != nil {
			return err
		}
		if err := binary.Write(w, binary.LittleEndian, int32(l.offset)); err != nil {
			return err
		}
		if hasKV {
			if err := writeSpillArray(w, l.K); err != nil {
				return fmt.Errorf("kv_cache: write layer %d K: %w", i, err)
			}
			if err := writeSpillArray(w, l.V); err != nil {
				return fmt.Errorf("kv_cache: write layer %d V: %w", i, err)
			}
		}
		if hasState {
			if err := writeSpillArray(w, l.State); err != nil {
				return fmt.Errorf("kv_cache: write layer %d State: %w", i, err)
			}
			if err := writeSpillArray(w, l.ConvState); err != nil {
				return fmt.Errorf("kv_cache: write layer %d ConvState: %w", i, err)
			}
		}
	}
	hasHidden := c.lastHidden != nil
	if err := binary.Write(w, binary.LittleEndian, hasHidden); err != nil {
		return err
	}
	if hasHidden {
		if err := writeSpillArray(w, c.lastHidden); err != nil {
			return fmt.Errorf("kv_cache: write last hidden: %w", err)
		}
	}
	return w.Flush()
}

func writeSpillArray(w io.Writer, a tensor.Array) error {
	shape := a.Shape()
	if err := binary.Write(w, binary.LittleEndian, uint32(len(shape))); err != nil {
		return err
	}
	for _, d := range shape {
		if err := binary.Write(w, binary.LittleEndian, int32(d)); err != nil {
			return err
		}
	}
	if err := binary.Write(w, binary.LittleEndian, int32(a.Dtype())); err != nil {
		return err
	}
	data, err := a.RawBytes()
	if err != nil {
		return fmt.Errorf("raw bytes: %w", err)
	}
	if err := binary.Write(w, binary.LittleEndian, uint64(len(data))); err != nil {
		return err
	}
	_, err = w.Write(data)
	return err
}

// LoadKVCacheFromDisk reconstructs a cache previously written by SaveToDisk.
// The returned cache's arrays are freshly allocated on s/backend — safe to
// use from any thread that owns a valid stream registration (see
// Model.runOnGPUThread).
func LoadKVCacheFromDisk(path string, s tensor.Stream, backend tensor.Backend) (_ *KVCache, err error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("kv_cache: open %s: %w", path, err)
	}
	defer f.Close()
	return ReadSpill(f, s, backend)
}

// ReadSpill reconstructs a cache from the spill format, reading from r. It is
// the reader half of WriteSpill, exposed so a caller that wraps the payload
// in its own container can decode it (see prefix_store.go).
func ReadSpill(r io.Reader, s tensor.Stream, backend tensor.Backend) (_ *KVCache, err error) {
	r = bufio.NewReader(r)
	var magic [4]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		return nil, fmt.Errorf("kv_cache: read magic: %w", err)
	}
	if magic != kvSpillMagic {
		return nil, fmt.Errorf("kv_cache: not a spilled cache payload")
	}
	var version, numLayers uint32
	if err := binary.Read(r, binary.LittleEndian, &version); err != nil {
		return nil, err
	}
	if version != kvSpillVersion && version != 2 {
		return nil, fmt.Errorf("kv_cache: unsupported spill version %d", version)
	}
	if err := binary.Read(r, binary.LittleEndian, &numLayers); err != nil {
		return nil, err
	}

	c := NewKVCache(int(numLayers), s, backend)
	// On any error partway through, free whatever arrays were already
	// reconstructed so a bad file can't leak GPU memory.
	defer func() {
		if err != nil {
			c.Free()
		}
	}()

	for i := range int(numLayers) {
		var init bool
		if err := binary.Read(r, binary.LittleEndian, &init); err != nil {
			return nil, err
		}
		if !init {
			continue
		}
		var hasKV, hasState bool
		var capacity, used int32
		if err := binary.Read(r, binary.LittleEndian, &hasKV); err != nil {
			return nil, err
		}
		if err := binary.Read(r, binary.LittleEndian, &hasState); err != nil {
			return nil, err
		}
		if err := binary.Read(r, binary.LittleEndian, &capacity); err != nil {
			return nil, err
		}
		if err := binary.Read(r, binary.LittleEndian, &used); err != nil {
			return nil, err
		}
		var offset int32
		if version >= 3 {
			if err := binary.Read(r, binary.LittleEndian, &offset); err != nil {
				return nil, err
			}
		}
		l := &KVCacheLayer{capacity: int(capacity), used: int(used), offset: int(offset)}
		if hasKV {
			if l.K, err = readSpillArray(r, backend); err != nil {
				return nil, fmt.Errorf("kv_cache: read layer %d K: %w", i, err)
			}
			if l.V, err = readSpillArray(r, backend); err != nil {
				return nil, fmt.Errorf("kv_cache: read layer %d V: %w", i, err)
			}
		}
		if hasState {
			if l.State, err = readSpillArray(r, backend); err != nil {
				return nil, fmt.Errorf("kv_cache: read layer %d State: %w", i, err)
			}
			if l.ConvState, err = readSpillArray(r, backend); err != nil {
				return nil, fmt.Errorf("kv_cache: read layer %d ConvState: %w", i, err)
			}
		}
		c.layers[i] = l
		c.initialized[i] = true
	}
	var hasHidden bool
	if err := binary.Read(r, binary.LittleEndian, &hasHidden); err != nil {
		return nil, err
	}
	if hasHidden {
		h, herr := readSpillArray(r, backend)
		if herr != nil {
			return nil, fmt.Errorf("kv_cache: read last hidden: %w", herr)
		}
		c.lastHidden = h
	}
	return c, nil
}

func readSpillArray(r io.Reader, backend tensor.Backend) (tensor.Array, error) {
	var ndim uint32
	if err := binary.Read(r, binary.LittleEndian, &ndim); err != nil {
		return nil, err
	}
	shape := make([]int, ndim)
	for i := range shape {
		var d int32
		if err := binary.Read(r, binary.LittleEndian, &d); err != nil {
			return nil, err
		}
		shape[i] = int(d)
	}
	var dtype int32
	if err := binary.Read(r, binary.LittleEndian, &dtype); err != nil {
		return nil, err
	}
	var byteLen uint64
	if err := binary.Read(r, binary.LittleEndian, &byteLen); err != nil {
		return nil, err
	}
	data := make([]byte, byteLen)
	if _, err := io.ReadFull(r, data); err != nil {
		return nil, err
	}
	return backend.NewArrayFromBytes(data, shape, tensor.Dtype(dtype))
}
