//go:build darwin && arm64 && cgo

package qwen4

import "github.com/sprout-foundry/sinter/mlx"

// xorFolds combines one-element arrays under XOR and consumes them all.
func xorFolds(s *mlx.Stream, xs ...*mlx.Array) (*mlx.Array, error) {
	out := xs[0]
	for _, x := range xs[1:] {
		next, err := mlx.BitwiseXOR(out, x, s)
		out.Free()
		x.Free()
		if err != nil {
			return nil, err
		}
		out = next
	}
	return out, nil
}

// rows returns one row index per head as a [heads] int64 array: the same
// indices ngramHash.rows gives for the last token of tok. tok is the
// [ngram] int64 window ordered oldest first; the caller owns it.
//
// Matching ngramHash.rows: token i takes multiplier ngram-1-i, since the host
// hash indexes from the newest token. The 2-gram hash is the n-gram hash
// without its oldest term. A token reads as EOS when a newer token in the
// window is EOS.
func (th *tensorHash) rows(tok *mlx.Array, s *mlx.Stream) (*mlx.Array, error) {
	n := th.ngram
	tokens := make([]*mlx.Array, 0, n)
	defer freeMLX(tokens)
	for i := 0; i < n; i++ {
		t, err := mlx.Slice(tok, []int{0, i}, []int{1, i + 1}, []int{1, 1}, s)
		if err != nil {
			return nil, err
		}
		tokens = append(tokens, t)
	}
	// An EOS at distance two or more masks every older token; the token
	// directly before the current one is never replaced. With ngram == 3
	// that is exactly: tokens[0] reads as EOS when tokens[1] is EOS.
	if n >= 3 {
		isEOS, err := mlx.Equal(tokens[1], th.eos, s)
		if err != nil {
			return nil, err
		}
		masked, err := mlx.Where(isEOS, th.eos, tokens[0], s)
		isEOS.Free()
		if err != nil {
			return nil, err
		}
		tokens[0].Free()
		tokens[0] = masked
	}

	// term(i) is token i times its multiplier, as a [1] int64 array.
	term := func(i int) (*mlx.Array, error) {
		mult, err := mlx.Slice(th.mults, []int{n - 1 - i}, []int{n - i}, []int{1}, s)
		if err != nil {
			return nil, err
		}
		prod, err := mlx.Multiply(tokens[i], mult, s)
		mult.Free()
		if err != nil {
			return nil, err
		}
		return prod, err
	}
	fullTerms := make([]*mlx.Array, 0, n)
	for i := 0; i < n; i++ {
		p, err := term(i)
		if err != nil {
			freeMLX(fullTerms)
			return nil, err
		}
		fullTerms = append(fullTerms, p)
	}
	// fullTerms[1:] is the 2-gram hash, so both are built before anything
	// is consumed.
	shortTerms := make([]*mlx.Array, 0, n-1)
	for i := 1; i < n; i++ {
		p, err := term(i)
		if err != nil {
			freeMLX(fullTerms)
			freeMLX(shortTerms)
			return nil, err
		}
		shortTerms = append(shortTerms, p)
	}
	full, err := xorFolds(s, fullTerms...)
	if err != nil {
		freeMLX(shortTerms)
		return nil, err
	}
	short, err := xorFolds(s, shortTerms...)
	if err != nil {
		full.Free()
		return nil, err
	}

	fullRow, err := mlx.Remainder(full, th.tableSizes, s)
	full.Free()
	if err != nil {
		short.Free()
		return nil, err
	}
	shortRow, err := mlx.Remainder(short, th.tableSizes, s)
	short.Free()
	if err != nil {
		fullRow.Free()
		return nil, err
	}
	one, err := mlx.NewArrayFromInt64([]int64{1}, []int{1})
	if err != nil {
		fullRow.Free()
		shortRow.Free()
		return nil, err
	}
	defer one.Free()
	isFull, err := mlx.Equal(th.fullHead, one, s)
	if err != nil {
		fullRow.Free()
		shortRow.Free()
		return nil, err
	}
	defer isFull.Free()
	rows, err := mlx.Where(isFull, fullRow, shortRow, s)
	fullRow.Free()
	shortRow.Free()
	if err != nil {
		return nil, err
	}
	flat, err := mlx.Reshape(rows, []int{th.heads}, s)
	rows.Free()
	return flat, err
}

// freeMLX frees every non-nil array in xs.
func freeMLX(xs []*mlx.Array) {
	for _, x := range xs {
		if x != nil {
			x.Free()
		}
	}
}
