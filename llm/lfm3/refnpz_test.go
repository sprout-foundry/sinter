//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package lfm3

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// liveModelDir is the LFM3-VL-2B MLX conversion, when present.
func liveModelDir(t *testing.T) string {
	t.Helper()
	dir := os.Getenv("LFM3_MODEL_DIR")
	if dir == "" {
		dir = filepath.Join(os.Getenv("HOME"), ".sprout-local", "models", "lfm3-vl-2b-4bit")
	}
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		t.Skipf("no model at %s (set LFM3_MODEL_DIR)", dir)
	}
	return dir
}

// refDir holds the reference dumps written by ref_dump.py.
func refDir() string {
	if d := os.Getenv("LFM3_REF_DIR"); d != "" {
		return d
	}
	return "/tmp/sprout/lfm3"
}

// npzMember returns the decompressed bytes of one member of a numpy .npz.
func npzMember(t *testing.T, path, name string) []byte {
	t.Helper()
	zr, err := zip.OpenReader(path)
	if err != nil {
		t.Skipf("reference %s unavailable: %v", path, err)
	}
	defer zr.Close()
	for _, f := range zr.File {
		if f.Name == name+".npy" {
			rc, err := f.Open()
			if err != nil {
				t.Fatalf("open %s/%s: %v", path, name, err)
			}
			var buf bytes.Buffer
			if _, err := buf.ReadFrom(rc); err != nil {
				t.Fatalf("read %s/%s: %v", path, name, err)
			}
			rc.Close()
			return buf.Bytes()
		}
	}
	t.Fatalf("member %q not found in %s", name, path)
	return nil
}

// npyHeader parses the npy preamble and returns the data offset and shape.
func npyHeader(t *testing.T, b []byte) (int, []int) {
	t.Helper()
	if len(b) < 10 || string(b[:6]) != "\x93NUMPY" {
		t.Fatal("not an npy payload")
	}
	hl := int(binary.LittleEndian.Uint16(b[8:10]))
	h := b[10 : 10+hl]
	var shape []int
	i := bytes.Index(h, []byte("shape"))
	if i < 0 {
		t.Fatal("npy header has no shape")
	}
	rest := h[i:]
	for j := 0; j < len(rest); j++ {
		c := rest[j]
		if c == ')' {
			break
		}
		if c < '0' || c > '9' {
			continue
		}
		k := j
		for k < len(rest) && rest[k] >= '0' && rest[k] <= '9' {
			k++
		}
		var n int
		for _, d := range rest[j:k] {
			n = n*10 + int(d-'0')
		}
		shape = append(shape, n)
		j = k
	}
	return 10 + hl, shape
}

func npzFloat32(t *testing.T, path, name string) ([]float32, []int) {
	t.Helper()
	b := npzMember(t, path, name)
	off, shape := npyHeader(t, b)
	body := b[off:]
	out := make([]float32, len(body)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(body[i*4:]))
	}
	return out, shape
}

func npzInt64(t *testing.T, path, name string) []int {
	t.Helper()
	b := npzMember(t, path, name)
	off, _ := npyHeader(t, b)
	body := b[off:]
	out := make([]int, len(body)/8)
	for i := range out {
		out[i] = int(int64(binary.LittleEndian.Uint64(body[i*8:])))
	}
	return out
}

// compareLogits reports the max and mean absolute difference between two
// logits vectors and whether they share an argmax.
func compareLogits(got, want []float32) (maxDiff, meanDiff float64, sameArgmax bool) {
	if len(got) != len(want) {
		return math.Inf(1), math.Inf(1), false
	}
	sum := 0.0
	for i := range got {
		d := math.Abs(float64(got[i] - want[i]))
		if d > maxDiff {
			maxDiff = d
		}
		sum += d
	}
	return maxDiff, sum / float64(len(got)), argmax(got) == argmax(want)
}
