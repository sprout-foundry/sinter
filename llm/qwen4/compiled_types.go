//go:build darwin && arm64 && cgo

package qwen4

import "github.com/sprout-foundry/sinter/mlx"

// compiledDecode holds one generation's compiled decode closure and the
// per-layer state it reads and rewrites.
//
// The step's cache state becomes explicit closure I/O. Each decoder layer
// contributes a pair of arrays, always two so the layout stays uniform:
//
//	full attention  (kBuf, vBuf)         fixed-capacity K/V, [1, kvHeads, cap, headDim]
//	DeltaNet        (state, conv)        recurrent state and trailing conv rows
//	PLE             (ngram window, conv) the last ngram-1 tokens and conv rows
//
// A layer with both a DeltaNet and a PLE block owns two slots: the PLE pair
// comes first, since PLE runs before the attention sublayer.
type compiledDecode struct {
	closure *mlx.Closure
	plain   *mlx.Closure
	cap     int
	// slots is flattened per-layer state in closure input order; each
	// entry is (a, b) for the pair above.
	slots [][2]*mlx.Array
	// kinds[i] says what slots[i] holds, which decides how it is seeded.
	kinds []compiledKind
	// index of each layer's first slot in slots.
	layerSlot []int
	stream    *mlx.Stream
	// hashes holds one device n-gram hash per PLE layer, in layer order.
	hashes []*tensorHash
}

type compiledKind uint8

const (
	kindKV compiledKind = iota
	kindDelta
	kindPLE
)

// compiledCap rounds the K/V capacity so one capacity serves most
// generation budgets.
const compiledCapStep = 256

func roundUpCap(n int) int { return ((n + compiledCapStep - 1) / compiledCapStep) * compiledCapStep }

func (cd *compiledDecode) free() {
	if cd.closure != nil {
		cd.closure.Free()
		cd.closure = nil
	}
	if cd.plain != nil {
		cd.plain.Free()
		cd.plain = nil
	}
	for _, s := range cd.slots {
		for _, a := range s {
			if a != nil {
				a.Free()
			}
		}
	}
	cd.slots = nil
	for _, th := range cd.hashes {
		th.free()
	}
	cd.hashes = nil
}
