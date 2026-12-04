//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// forwardLayer is one decoder layer over the hyper-connection residual:
// PLE, then attention and MoE sublayers, each wrapped by a hyper-connection.
func (m *Model) forwardLayer(hyper tensor.Array, l *decoderLayer, i int, ids []int64, startPos int, cache *llm.KVCache) (tensor.Array, error) {
	b, s := m.b, m.s
	if l.ple != nil {
		out, err := l.ple.forward(hyper, ids, cache, b, s)
		if err != nil {
			return nil, err
		}
		freeArr(hyper)
		hyper = out
	}

	x, inj, err := l.attnHC.forward(hyper, b, s)
	if err != nil {
		return nil, err
	}
	var attn tensor.Array
	if l.linearAttn != nil {
		attn, err = l.linearAttn.forward(x, cache, i, b, s)
	} else {
		attn, err = l.selfAttn.forward(x, cache, i, startPos, b, s)
	}
	x.Free()
	if err != nil {
		inj.Free()
		return nil, err
	}
	newHyper, err := inject(b, s, hyper, attn, inj, l.attnHC.hc)
	attn.Free()
	inj.Free()
	if err != nil {
		return nil, err
	}
	freeArr(hyper)
	hyper = newHyper

	x, inj, err = l.mlpHC.forward(hyper, b, s)
	if err != nil {
		return nil, err
	}
	mlpOut, err := l.moe.forward(x, b, s)
	x.Free()
	if err != nil {
		inj.Free()
		return nil, err
	}
	newHyper, err = inject(b, s, hyper, mlpOut, inj, l.mlpHC.hc)
	mlpOut.Free()
	inj.Free()
	if err != nil {
		return nil, err
	}
	freeArr(hyper)
	return newHyper, nil
}

// embed looks up the token embeddings and tiles them across the residual's
// hc streams: [B, S, hc*d].
func (m *Model) embed(ids tensor.Array) (tensor.Array, error) {
	emb, err := m.w.embed.Lookup(ids, m.b, m.s)
	if err != nil {
		return nil, fmt.Errorf("embedding lookup: %w", err)
	}
	defer emb.Free()
	flat, err := m.b.SqueezeAxis(emb, 2, m.s)
	if err != nil {
		return nil, err
	}
	defer flat.Free()
	return tileStreams(m.b, m.s, flat, m.cfg.HCCount)
}

// tileStreams repeats x's last axis hc times, interleaved per stream:
// [B, S, d] -> [B, S, hc, d] -> [B, S, hc*d].
func tileStreams(b tensor.Backend, s tensor.Stream, x tensor.Array, hc int) (tensor.Array, error) {
	shape := x.Shape()
	last := len(shape) - 1
	expanded, err := b.Reshape(x, append(append([]int{}, shape[:last]...), 1, shape[last]), s)
	if err != nil {
		return nil, err
	}
	defer expanded.Free()
	tiled, err := b.RepeatAxis(expanded, hc, last, s)
	if err != nil {
		return nil, err
	}
	defer tiled.Free()
	return b.Reshape(tiled, append(append([]int{}, shape[:last]...), hc*shape[last]), s)
}

// setLastHidden retains the hyper state at the last position of the chunk:
// [B, S, hc*d] -> [1, 1, hc*d].
func (m *Model) setLastHidden(hyper tensor.Array, seqLen int) error {
	freeArr(m.lastHidden)
	m.lastHidden = nil
	var last tensor.Array
	if seqLen > 1 {
		width := hyper.Shape()[len(hyper.Shape())-1]
		sliced, err := m.b.Slice(hyper, []int{0, seqLen - 1, 0}, []int{1, seqLen, width}, []int{1, 1, 1}, m.s)
		if err != nil {
			return fmt.Errorf("slice last hidden: %w", err)
		}
		last = sliced
	} else {
		last = m.b.RetainArray(hyper)
	}
	m.lastHidden = last
	return nil
}
