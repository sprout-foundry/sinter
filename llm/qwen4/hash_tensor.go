//go:build darwin && arm64 && cgo

package qwen4

import "github.com/sprout-foundry/sinter/mlx"

// tensorHash is the compiled-decode form of ngramHash: the same row indices
// computed on device, so a decode step never reads a token back to the host.
// Token ids arrive as a [ngram] int64 array ending at the token being
// decoded. Each multiplier stays below MaxInt64/vocab, so the products and
// their XOR are exact in int64.
type tensorHash struct {
	ngram      int
	heads      int
	sizes      []int64
	shortHeads int
	mults      *mlx.Array // [ngram] int64
	tableSizes *mlx.Array // [heads] int64
	eos        *mlx.Array // [1] int64
	// fullHead is [heads] int64: 1 where the head reads the n-gram hash, 0
	// where it reads the 2-gram hash. Compared against one in rows.
	fullHead *mlx.Array
}

func newTensorHash(h *ngramHash) (*tensorHash, error) {
	th := &tensorHash{ngram: h.ngram, sizes: h.sizes, shortHeads: h.hpg, heads: len(h.sizes)}
	mults := make([]int64, len(h.mults))
	for i, m := range h.mults {
		mults[i] = int64(m)
	}
	full := make([]int64, len(h.sizes))
	for i := range full {
		if i >= th.shortHeads {
			full[i] = 1
		}
	}
	var err error
	if th.mults, err = mlx.NewArrayFromInt64(mults, []int{len(mults)}); err != nil {
		return nil, err
	}
	if th.tableSizes, err = mlx.NewArrayFromInt64(h.sizes, []int{len(h.sizes)}); err != nil {
		th.mults.Free()
		return nil, err
	}
	if th.eos, err = mlx.NewArrayFromInt64([]int64{h.eos}, []int{1}); err != nil {
		th.tableSizes.Free()
		th.mults.Free()
		return nil, err
	}
	if th.fullHead, err = mlx.NewArrayFromInt64(full, []int{len(full)}); err != nil {
		th.eos.Free()
		th.tableSizes.Free()
		th.mults.Free()
		return nil, err
	}
	return th, nil
}

func (th *tensorHash) free() {
	th.mults.Free()
	th.tableSizes.Free()
	th.eos.Free()
	th.fullHead.Free()
}

// product returns tok[i] * mults[m] as a [1] int64 array.
func (th *tensorHash) product(tok *mlx.Array, i, m int, s *mlx.Stream) (*mlx.Array, error) {
	t, err := mlx.Slice(tok, []int{i}, []int{i + 1}, []int{1}, s)
	if err != nil {
		return nil, err
	}
	mult, err := mlx.Slice(th.mults, []int{m}, []int{m + 1}, []int{1}, s)
	if err != nil {
		t.Free()
		return nil, err
	}
	prod, err := mlx.Multiply(t, mult, s)
	t.Free()
	mult.Free()
	return prod, err
}
