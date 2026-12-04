//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import "math"

// mergeOrderRC returns the patch (row, col) coordinates of one image's grid
// in merge-block order: blocks row-major, then the 2x2 block inside each.
// The vision pixels arrive in this order, so every per-patch array must too.
func mergeOrderRC(h, w, merge int) (rows, cols []int) {
	if merge <= 1 {
		merge = 1
	}
	bw := w / merge
	n := h * w
	rows = make([]int, n)
	cols = make([]int, n)
	for within := 0; within < n; within++ {
		inCol := within % merge
		inRow := (within / merge) % merge
		blockCol := (within / (merge * merge)) % bw
		blockRow := within / (merge * merge * bw)
		rows[within] = blockRow*merge + inRow
		cols[within] = blockCol*merge + inCol
	}
	return rows, cols
}

// axisTaps returns the bilinear taps into a side-length source table for the
// given target positions, with align_corners semantics: the first and last
// target positions map exactly onto the first and last source entries.
func axisTaps(index []int, size, side int) (taps [][2]int, weights [][2]float32) {
	n := len(index)
	taps = make([][2]int, n)
	weights = make([][2]float32, n)
	den := size - 1
	if den < 1 {
		den = 1
	}
	for i, idx := range index {
		src := float64(idx) * float64(side-1) / float64(den)
		fl := int(math.Floor(src))
		taps[i] = [2]int{clampTap(fl, side), clampTap(fl+1, side)}
		// The hat kernel is measured from the unclamped tap positions, so a
		// tap pushed outside the table gets zero weight rather than a second
		// full share of the border entry it was clamped onto.
		weights[i] = [2]float32{
			float32(math.Max(0, 1-math.Abs(src-float64(fl)))),
			float32(math.Max(0, 1-math.Abs(src-float64(fl+1)))),
		}
	}
	return taps, weights
}

func clampTap(i, side int) int {
	if i < 0 {
		return 0
	}
	if i > side-1 {
		return side - 1
	}
	return i
}

// posInterp returns, for one image grid, the four table indices and weights
// resampling the side x side position table onto the (h, w) patch grid.
// Index i of the result corresponds to patch i in merge order.
func posInterp(h, w, merge, side int) (indices [][4]int32, weights [][4]float32) {
	rows, cols := mergeOrderRC(h, w, merge)
	hT, hW := axisTaps(rows, h, side)
	wT, wW := axisTaps(cols, w, side)
	n := len(rows)
	indices = make([][4]int32, n)
	weights = make([][4]float32, n)
	for i := 0; i < n; i++ {
		k := 0
		for a := 0; a < 2; a++ {
			for bb := 0; bb < 2; bb++ {
				indices[i][k] = int32(hT[i][a]*side + wT[i][bb])
				weights[i][k] = hW[i][a] * wW[i][bb]
				k++
			}
		}
	}
	return indices, weights
}

// axialPositionIDs returns the (h, w) coordinate of each patch in merge
// order, repeated for each of t frames.
func axialPositionIDs(t, h, w, merge int) (hs, ws []int32) {
	rows, cols := mergeOrderRC(h, w, merge)
	n := len(rows) * t
	hs = make([]int32, 0, n)
	ws = make([]int32, 0, n)
	for f := 0; f < t; f++ {
		for i := range rows {
			hs = append(hs, int32(rows[i]))
			ws = append(ws, int32(cols[i]))
		}
	}
	return hs, ws
}
