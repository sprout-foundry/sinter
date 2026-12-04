//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"encoding/json"
	"math"
	"os"
	"testing"
)

type posCase struct {
	T       int         `json:"t"`
	H       int         `json:"h"`
	W       int         `json:"w"`
	Indices [][]int32   `json:"indices"`
	Weights [][]float32 `json:"weights"`
	PosH    []int32     `json:"pos_h"`
	PosW    []int32     `json:"pos_w"`
}

// The fixture comes from an independent numpy transcription of the
// upstream helpers in transformers/vision_utils.py.
func TestVisionPosInterpMatchesReference(t *testing.T) {
	data, err := os.ReadFile("testdata/vision_pos.json")
	if err != nil {
		t.Fatal(err)
	}
	var fixture struct {
		Side  int       `json:"side"`
		Cases []posCase `json:"cases"`
	}
	if err := json.Unmarshal(data, &fixture); err != nil {
		t.Fatal(err)
	}
	for _, c := range fixture.Cases {
		merge := 2
		idx, w := posInterp(c.H, c.W, merge, fixture.Side)
		if len(idx) != len(c.Indices) {
			t.Fatalf("%v: got %d rows, want %d", c, len(idx), len(c.Indices))
		}
		for i := range idx {
			for k := 0; k < 4; k++ {
				if idx[i][k] != c.Indices[i][k] {
					t.Errorf("grid %dx%d patch %d tap %d: index %d, want %d", c.H, c.W, i, k, idx[i][k], c.Indices[i][k])
				}
				if diff := math.Abs(float64(w[i][k] - c.Weights[i][k])); diff > 1e-6 {
					t.Errorf("grid %dx%d patch %d tap %d: weight %v, want %v", c.H, c.W, i, k, w[i][k], c.Weights[i][k])
				}
			}
			var sum float32
			for k := 0; k < 4; k++ {
				sum += w[i][k]
			}
			if math.Abs(float64(sum-1)) > 1e-5 {
				t.Errorf("grid %dx%d patch %d: weights sum to %v, want 1", c.H, c.W, i, sum)
			}
		}

		hs, ws := axialPositionIDs(c.T, c.H, c.W, merge)
		if len(hs) != len(c.PosH) || len(ws) != len(c.PosW) {
			t.Fatalf("%v: got %d position ids, want %d", c, len(hs), len(c.PosH))
		}
		for i := range hs {
			if hs[i] != c.PosH[i] || ws[i] != c.PosW[i] {
				t.Errorf("grid t=%d %dx%d patch %d: pos (%d,%d), want (%d,%d)", c.T, c.H, c.W, i, hs[i], ws[i], c.PosH[i], c.PosW[i])
			}
		}
	}
}

// A target grid the same size as the table must read it back unchanged.
func TestVisionPosInterpIdentity(t *testing.T) {
	const side = 48
	idx, w := posInterp(side, side, 2, side)
	if len(idx) != side*side {
		t.Fatalf("got %d rows, want %d", len(idx), side*side)
	}
	rows, cols := mergeOrderRC(side, side, 2)
	for i := range idx {
		want := int32(rows[i]*side + cols[i])
		identity := idx[i][0] == want && w[i][0] == 1 && w[i][1] == 0 && w[i][2] == 0 && w[i][3] == 0
		if !identity {
			// Border rows can split the weight between two equal taps.
			var got float32
			for k := 0; k < 4; k++ {
				if idx[i][k] == want {
					got += w[i][k]
				} else if w[i][k] != 0 {
					t.Fatalf("patch %d: tap %d -> %d has nonzero weight", i, k, idx[i][k])
				}
			}
			if got != 1 {
				t.Fatalf("patch %d: weight on own entry is %v", i, got)
			}
		}
	}
}
