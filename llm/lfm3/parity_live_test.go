//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package lfm3

import (
	"path/filepath"
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/llm/vision"
	"github.com/sprout-foundry/sinter/tensor"
)

// testBackend returns the first available GPU backend and its default stream.
func testBackend(t *testing.T) (tensor.Backend, tensor.Stream) {
	t.Helper()
	for _, b := range tensor.RegisteredBackends() {
		if b.Available() {
			s, err := b.DefaultGPUStream()
			if err != nil {
				t.Fatalf("stream: %v", err)
			}
			return b, s
		}
	}
	t.Skip("no GPU backend available")
	return nil, nil
}

// loadLive loads the reference checkpoint through the package's own
// constructor, bypassing llm.NewModel so tests can drive ForwardPrefill with
// exact token ids.
func loadLive(t *testing.T) (*Model, tensor.Backend, tensor.Stream) {
	t.Helper()
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)

	b, s := testBackend(t)
	t.Cleanup(s.Free)

	dir := liveModelDir(t)
	cfg, err := llm.LoadConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	arch, err := New(cfg, b)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	m := arch.(*Model)
	t.Cleanup(m.FreeWeights)
	if err := m.InitWeights(filepath.Join(dir, "model.safetensors"), s); err != nil {
		t.Fatalf("InitWeights: %v", err)
	}
	m.SetStream(s)
	return m, b, s
}

func idsArray(t *testing.T, b tensor.Backend, s tensor.Stream, ids []int) tensor.Array {
	t.Helper()
	i32 := make([]int32, len(ids))
	for i, v := range ids {
		i32[i] = int32(v)
	}
	a, err := b.NewArrayFromInt32(i32, []int{1, len(ids)})
	if err != nil {
		t.Fatalf("ids array: %v", err)
	}
	return a
}

func argmax(v []float32) int {
	bi := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[bi] {
			bi = i
		}
	}
	return bi
}

func TestLFM3TextParityLive(t *testing.T) {
	m, b, s := loadLive(t)

	ref := filepath.Join("/tmp/sprout/lfm3", "ref_text.npz")
	ids := npzInt64(t, ref, "input_ids")
	all, _ := npzFloat32(t, ref, "logits")
	vocab := m.cfg.VocabSize
	if len(all) != len(ids)*vocab {
		t.Fatalf("reference has %d values, want %d*%d", len(all), len(ids), vocab)
	}
	lastRef := all[(len(ids)-1)*vocab:]

	cache := llm.NewKVCache(m.CacheSlots(), s, b)
	defer cache.Free()
	idsA := idsArray(t, b, s, ids)
	defer idsA.Free()

	logits, err := m.ForwardPrefill(idsA, len(ids), cache)
	if err != nil {
		t.Fatalf("ForwardPrefill: %v", err)
	}
	if len(logits) != vocab {
		t.Fatalf("got %d logits, want %d", len(logits), vocab)
	}

	maxDiff, meanDiff, same := compareLogits(logits, lastRef)
	t.Logf("last position vs reference: max %.4f mean %.5f argmax %d/%d", maxDiff, meanDiff, argmax(logits), argmax(lastRef))
	if !same {
		t.Errorf("argmax differs: got %d, want %d", argmax(logits), argmax(lastRef))
	}
	if maxDiff > 0.5 {
		t.Errorf("max abs diff %.4f (mean %.5f)", maxDiff, meanDiff)
	}
}

// TestLFM3DecodeParityLive prefills the reference prompt and then decodes
// greedily through the KV cache and conv states, requiring every step's
// argmax to match mlx-vlm's greedy continuation.
func TestLFM3DecodeParityLive(t *testing.T) {
	m, b, s := loadLive(t)

	ref := filepath.Join(refDir(), "ref_gen.npz")
	ids := npzInt64(t, ref, "input_ids")
	want := npzInt64(t, ref, "generated")
	if len(want) == 0 {
		t.Fatalf("reference has no generated tokens")
	}

	cache := llm.NewKVCache(m.CacheSlots(), s, b)
	defer cache.Free()
	idsA := idsArray(t, b, s, ids)
	defer idsA.Free()
	logits, err := m.ForwardPrefill(idsA, len(ids), cache)
	if err != nil {
		t.Fatalf("ForwardPrefill: %v", err)
	}

	var got []int
	next := argmax(logits)
	for step := 0; step < len(want); step++ {
		got = append(got, next)
		if next != want[step] {
			t.Fatalf("step %d: got %d, want %d (got so far %v, want %v)", step, next, want[step], got, want)
		}
		if step+1 == len(want) {
			break
		}
		logits, err = m.ForwardDecode(next, len(ids)+step, cache)
		if err != nil {
			t.Fatalf("ForwardDecode step %d: %v", step, err)
		}
		next = argmax(logits)
	}
	t.Logf("greedy decode matched %d steps: %v", len(got), got)
}

// TestLFM3VisionParityLive checks the vision tower and projector against
// mlx-vlm's features for the same pixel_values, then runs the full image
// prompt and compares logits.
func TestLFM3VisionParityLive(t *testing.T) {
	m, b, s := loadLive(t)
	if m.vision == nil {
		t.Fatal("model has no vision tower")
	}

	ref := filepath.Join(refDir(), "ref_image.npz")
	ids := npzInt64(t, ref, "input_ids")
	pv, pvShape := npzFloat32(t, ref, "pixel_values")
	featsRef, featShape := npzFloat32(t, ref, "features")
	allLogits, _ := npzFloat32(t, ref, "logits")
	gridArr := npzInt64(t, ref, "image_grid_thw")
	if len(pvShape) != 2 || len(featShape) != 2 || len(gridArr) != 3 {
		t.Fatalf("unexpected reference shapes pv=%v feats=%v grid=%v", pvShape, featShape, gridArr)
	}
	grid := [3]int{gridArr[0], gridArr[1], gridArr[2]}
	hidden := m.cfg.HiddenSize
	if featShape[1] != hidden {
		t.Fatalf("reference features have hidden %d, model %d", featShape[1], hidden)
	}
	nTokens := m.ImageTokens(grid)
	if nTokens != featShape[0] {
		t.Fatalf("ImageTokens=%d but reference has %d features", nTokens, featShape[0])
	}

	// 1. Tower + projector on the reference pixels.
	pix := &vision.Pixels{Data: pv, GridTHW: grid, ResizedHeight: grid[1] * 16, ResizedWidth: grid[2] * 16}
	got, err := m.encodeImages([]*vision.Pixels{pix})
	if err != nil {
		t.Fatalf("encodeImages: %v", err)
	}
	gotF, err := m.toFloat32(got)
	got.Free()
	if err != nil {
		t.Fatalf("features: %v", err)
	}
	maxDiff, meanDiff, _ := compareLogits(gotF, featsRef)
	t.Logf("vision features vs reference (%d x %d): max %.4f mean %.5f", nTokens, hidden, maxDiff, meanDiff)
	if maxDiff > 0.25 {
		t.Errorf("vision features max abs diff %.4f (mean %.5f)", maxDiff, meanDiff)
	}

	// 2. End to end: the marker tokens are replaced by the encoded features.
	nImg := 0
	start := -1
	for i, id := range ids {
		if id == m.cfg.ImageTokenID {
			if start < 0 {
				start = i
			}
			nImg++
		}
	}
	if start < 0 || nImg != nTokens {
		t.Fatalf("reference prompt has %d image tokens at %d, want %d contiguous", nImg, start, nTokens)
	}

	cache := llm.NewKVCache(m.CacheSlots(), s, b)
	defer cache.Free()
	idsA := idsArray(t, b, s, ids)
	defer idsA.Free()
	logits, _, err := m.ForwardPrefillImages(idsA, len(ids), []llm.ImageInput{{Start: start, GridTHW: grid}}, []*vision.Pixels{pix}, cache)
	if err != nil {
		t.Fatalf("ForwardPrefillImages: %v", err)
	}
	vocab := m.cfg.VocabSize
	lastRef := allLogits[(len(ids)-1)*vocab:]
	maxDiff, meanDiff, same := compareLogits(logits, lastRef)
	t.Logf("image prompt logits vs reference: max %.4f mean %.5f argmax %d/%d", maxDiff, meanDiff, argmax(logits), argmax(lastRef))
	if !same {
		t.Errorf("argmax differs: got %d, want %d", argmax(logits), argmax(lastRef))
	}
	if maxDiff > 0.5 {
		t.Errorf("image logits max abs diff %.4f (mean %.5f)", maxDiff, meanDiff)
	}
}

// TestLFM3LongPromptParityLive runs a prompt longer than the sliding
// window (256), so the local layers take the band-masked prefill path,
// and compares the last position's logits with the reference. It then
// prefills the same prompt in two chunks through ForwardPrefillFrom,
// which exercises the delta path with startPos past the window.
func TestLFM3LongPromptParityLive(t *testing.T) {
	m, b, s := loadLive(t)
	ref := filepath.Join(refDir(), "ref_long.npz")
	ids := npzInt64(t, ref, "input_ids")
	all, _ := npzFloat32(t, ref, "logits")
	vocab := m.cfg.VocabSize
	if len(ids) <= m.cfg.SlidingWindow {
		t.Fatalf("reference prompt has %d tokens, want more than window %d", len(ids), m.cfg.SlidingWindow)
	}
	lastRef := all[(len(ids)-1)*vocab:]
	check := func(name string, logits []float32) {
		maxDiff, meanDiff, same := compareLogits(logits, lastRef)
		t.Logf("%s: max %.4f mean %.5f argmax %d/%d", name, maxDiff, meanDiff, argmax(logits), argmax(lastRef))
		if !same {
			t.Errorf("%s: argmax %d, want %d", name, argmax(logits), argmax(lastRef))
		}
		if maxDiff > 0.5 {
			t.Errorf("%s: max abs diff %.4f (mean %.5f)", name, maxDiff, meanDiff)
		}
	}

	// One shot.
	cache := llm.NewKVCache(m.CacheSlots(), s, b)
	idsA := idsArray(t, b, s, ids)
	logits, err := m.ForwardPrefill(idsA, len(ids), cache)
	idsA.Free()
	cache.Free()
	if err != nil {
		t.Fatalf("ForwardPrefill: %v", err)
	}
	check("whole prompt", logits)

	// Two chunks: the first crosses the window, the second starts past it.
	cache = llm.NewKVCache(m.CacheSlots(), s, b)
	defer cache.Free()
	split := len(ids) - 100
	head := idsArray(t, b, s, ids[:split])
	if _, err := m.ForwardPrefill(head, split, cache); err != nil {
		t.Fatalf("prefill head: %v", err)
	}
	head.Free()
	tail := idsArray(t, b, s, ids[split:])
	defer tail.Free()
	logits, err = m.ForwardPrefillFrom(tail, len(ids)-split, split, cache)
	if err != nil {
		t.Fatalf("ForwardPrefillFrom: %v", err)
	}
	check("chunked prompt", logits)
}
