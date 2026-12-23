//go:build darwin && arm64 && cgo

package mlx

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestNewArrayFromFileReadsAtOffset(t *testing.T) {
	if !Available() {
		t.Skip("no Metal GPU")
	}
	want := make([]float32, 3*5)
	for i := range want {
		want[i] = float32(i) * 1.5
	}
	const off = 7 // unaligned, as safetensors data offsets are
	data := make([]byte, off+4*len(want)+3)
	for i, v := range want {
		binary.LittleEndian.PutUint32(data[off+4*i:], math.Float32bits(v))
	}
	path := filepath.Join(t.TempDir(), "w.bin")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })

	a, err := NewArrayFromFile(f, off, 4*len(want), []int{3, 5}, Float32)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Free()
	got, err := a.Float32Data()
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("element %d = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestNewArrayFromFileShortRead(t *testing.T) {
	path := filepath.Join(t.TempDir(), "short.bin")
	if err := os.WriteFile(path, make([]byte, 8), 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })
	if _, err := NewArrayFromFile(f, 0, 64, []int{16}, Float32); err == nil {
		t.Fatal("reading past the end of the file succeeded")
	}
}

// Weight mappings are excluded from children: fork() of a process holding
// gigabytes of them would otherwise copy-on-write map every page.
func TestNewArrayFromFileNotInheritedByChildren(t *testing.T) {
	if !Available() {
		t.Skip("no Metal GPU")
	}
	const n = 1 << 20
	path := filepath.Join(t.TempDir(), "w.bin")
	if err := os.WriteFile(path, make([]byte, n), 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })
	a, err := NewArrayFromFile(f, 0, n, []int{n}, UInt8)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Free()
	inherited, err := inheritedByChildren(a)
	if err != nil {
		t.Fatal(err)
	}
	if inherited {
		t.Fatal("weight mapping is inherited by child processes")
	}
}

func TestReadAtParallelSpansChunks(t *testing.T) {
	const off = 7
	n := 3*readChunk + 123
	data := make([]byte, off+n)
	for i := range data {
		data[i] = byte(i * 31)
	}
	path := filepath.Join(t.TempDir(), "w.bin")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })

	buf := make([]byte, n)
	if err := readAtParallel(f, buf, off); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(buf, data[off:]) {
		t.Fatal("bytes differ from the file")
	}
	if err := readAtParallel(f, make([]byte, n+1), off); err == nil {
		t.Fatal("read past the end succeeded")
	}
}
