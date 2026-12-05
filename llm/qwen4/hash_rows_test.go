//go:build darwin && arm64 && cgo

package qwen4

import (
	"math/rand"
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/mlx"
)

// The tensor hash must give the same rows as the host hash for every token
// window, including the EOS cases: an EOS in the n-gram makes every older
// token read as EOS.
func TestTensorHashMatchesHostHash(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	stream, err := mlx.DefaultGPUStream()
	if err != nil {
		t.Skipf("no GPU stream: %v", err)
	}
	defer stream.Free()

	cfg := &Config{NGramSize: 3, HeadsPerNGram: 8, NGramVocabSizeBase: 10_000_000, VocabSize: 248320, Seed: 1234}
	cfg.VocabSize = 248320
	host := newNgramHash(cfg, 0)
	// newNgramHash reads eosTokenID, which an empty config leaves at zero.
	host.eos = 248044

	th, err := newTensorHash(host)
	if err != nil {
		t.Fatal(err)
	}
	defer th.free()

	if got, want := len(host.sizes), host.heads; got != want {
		t.Fatalf("heads: got %d want %d", got, want)
	}

	eos := host.eos
	windows := [][]int64{
		{eos, eos, eos},
		{eos, eos, 5},
		{eos, 7, 9},
		{7, eos, 9},
		{7, eos, eos},
		{7, 9, eos},
		{248068, 248069, 248046},
		{1, 2, 3},
		{0, 0, 0},
	}
	rng := rand.New(rand.NewSource(7))
	for i := 0; i < 400; i++ {
		windows = append(windows, []int64{int64(rng.Intn(248320)), int64(rng.Intn(248320)), int64(rng.Intn(248320))})
	}

	for _, w := range windows {
		want := host.rows(w[:2], w[2:])
		tok, err := mlx.NewArrayFromInt64(w, []int{1, 3})
		if err != nil {
			t.Fatal(err)
		}
		gotArr, err := th.rows(tok, stream)
		if err != nil {
			t.Fatalf("window %v: %v", w, err)
		}
		got, err := gotArr.Int64Data()
		tok.Free()
		gotArr.Free()
		if err != nil {
			t.Fatal(err)
		}
		for h := range want {
			if got[h] != int64(want[h]) {
				t.Fatalf("window %v head %d: got %d want %d", w, h, got[h], want[h])
			}
		}
	}
}
