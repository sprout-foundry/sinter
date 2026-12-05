//go:build darwin && arm64 && cgo

package mlx

import (
	"math"
	"testing"
)

func TestBitwiseXORAndRemainderInt64(t *testing.T) {
	s, err := DefaultGPUStream()
	if err != nil {
		t.Skipf("no GPU stream: %v", err)
	}
	defer s.Free()
	// Values on the scale of the n-gram hash: token * multiplier stays

	// below MaxInt64 / vocab, and the XOR combines two such products.
	a64 := []int64{0, 1, 248068 * 12345678901, math.MaxInt64 / 3, -5}
	b64 := []int64{0, 3, 98765 * 12345678901, math.MaxInt64 / 7, 3}
	a, err := NewArrayFromInt64(a64, []int{5})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Free()
	b, err := NewArrayFromInt64(b64, []int{5})
	if err != nil {
		t.Fatal(err)
	}
	defer b.Free()

	x, err := BitwiseXOR(a, b, s)
	if err != nil {
		t.Fatalf("xor: %v", err)
	}
	defer x.Free()
	got, err := x.Int64Data()
	if err != nil {
		t.Fatal(err)
	}
	for i := range a64 {
		if want := a64[i] ^ b64[i]; got[i] != want {
			t.Errorf("xor[%d] = %d, want %d", i, got[i], want)
		}
	}

	m64 := []int64{1, 7, 1000003, 1000037, 4}
	m, err := NewArrayFromInt64(m64, []int{5})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Free()
	r, err := Remainder(a, m, s)
	if err != nil {
		t.Fatalf("remainder: %v", err)
	}
	defer r.Free()
	gotR, err := r.Int64Data()
	if err != nil {
		t.Fatal(err)
	}
	for i := range a64 {
		want := a64[i] % m64[i]
		if want < 0 {
			want += m64[i]
		}
		if gotR[i] != want {
			t.Errorf("remainder[%d] = %d, want %d", i, gotR[i], want)
		}
	}
}
