//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// convStates holds one layer visit's four short-convolution states: the
// trailing input rows each conv needs to see the same window on the next
// call. They are what makes single-token decode match a full prefill.
type convStates struct {
	kvKey    tensor.Array // k_sconv,      [B, kernel-1, kvDim]
	kvValue  tensor.Array // v_sconv,      [B, kernel-1, kvDim]
	attnPost tensor.Array // post_attn,    [B, kernel-1, hidden]
	mlpPost  tensor.Array // post_mlp,     [B, kernel-1, hidden]
}

func (c *convStates) free() {
	if c == nil {
		return
	}
	freeArr(c.kvKey)
	freeArr(c.kvValue)
	freeArr(c.attnPost)
	freeArr(c.mlpPost)
}

// loadConvStates reads a slot's convolution state. The KV cache carries two
// arrays per slot, so the four states are packed two-to-an-array along the
// channel axis: the key/value convs share a width, as do the two post convs.
// Returns empty states on the first visit.
func (m *Model) loadConvStates(cache *llm.KVCache, slot int) (*convStates, error) {
	cs := &convStates{}
	if cache == nil || !cache.IsInitialized(slot) {
		return cs, nil
	}
	kv, hidden, err := cache.GetState(slot)
	if err != nil {
		return nil, fmt.Errorf("conv state: %w", err)
	}
	if cs.kvKey, err = m.halfConv(kv, 0); err != nil {
		cs.free()
		return nil, err
	}
	if cs.kvValue, err = m.halfConv(kv, 1); err != nil {
		cs.free()
		return nil, err
	}
	if cs.attnPost, err = m.halfConv(hidden, 0); err != nil {
		cs.free()
		return nil, err
	}
	if cs.mlpPost, err = m.halfConv(hidden, 1); err != nil {
		cs.free()
		return nil, err
	}
	return cs, nil
}

// storeConvStates packs the four states into the slot's two cache arrays.
// Ownership of the arrays transfers to the cache. With materialize the packed
// arrays are evaluated now: the states are slices of the convs' whole padded
// inputs, and a multi-row call would otherwise keep every visit's inputs
// alive until the cache flushes.
func (m *Model) storeConvStates(cache *llm.KVCache, slot int, cs *convStates, materialize bool) error {
	kv, err := m.joinConv(cs.kvKey, cs.kvValue)
	if err != nil {
		return err
	}
	hidden, err := m.joinConv(cs.attnPost, cs.mlpPost)
	if err != nil {
		freeArr(kv)
		return err
	}
	if cache == nil {
		freeArr(kv)
		freeArr(hidden)
		return nil
	}
	if materialize {
		for _, a := range []tensor.Array{kv, hidden} {
			if a == nil {
				continue
			}
			if err := a.AsyncEval(); err != nil {
				freeArr(kv)
				freeArr(hidden)
				return fmt.Errorf("conv state eval: %w", err)
			}
		}
	}
	if err := cache.SetConvState(slot, kv, hidden); err != nil {
		freeArr(kv)
		freeArr(hidden)
		return fmt.Errorf("store conv state: %w", err)
	}
	return nil
}

// halfConv returns one half of a packed conv state along the channel axis.
func (m *Model) halfConv(packed tensor.Array, which int) (tensor.Array, error) {
	if packed == nil {
		return nil, nil
	}
	shape := packed.Shape()
	last := len(shape) - 1
	half := shape[last] / 2
	start := make([]int, len(shape))
	stop := append([]int{}, shape...)
	start[last] = which * half
	stop[last] = start[last] + half
	strides := make([]int, len(shape))
	for i := range strides {
		strides[i] = 1
	}
	out, err := m.b.Slice(packed, start, stop, strides, m.s)
	if err != nil {
		return nil, fmt.Errorf("conv state half: %w", err)
	}
	return out, nil
}

// joinConv packs two conv states along the channel axis.
func (m *Model) joinConv(a, b tensor.Array) (tensor.Array, error) {
	if a == nil || b == nil {
		// A missing half means the slot was never written; store nothing.
		return nil, nil
	}
	out, err := m.b.ConcatenateAxis([]tensor.Array{a, b}, -1, m.s)
	if err != nil {
		return nil, fmt.Errorf("join conv states: %w", err)
	}
	return out, nil
}
