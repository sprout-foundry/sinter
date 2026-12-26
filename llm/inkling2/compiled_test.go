//go:build cgo && darwin && arm64

package inkling2

import (
	"math"
	"runtime"
	"sort"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// TestCompiledMatchesEager greedy-decodes the same tokens through the eager
// and compiled paths. The two differ by bf16 rounding (the compiled path
// folds ops into kernels and attends over padded buffers), so the check is
// on logits: every step's softcapped logits must agree within a bound, and
// the argmax must match whenever the eager top two are not near-tied.
// Several steps are needed: state written back by one step (K/V rows, conv
// windows) is only read by the next, so a single step cannot catch a bad
// write-back.
func TestCompiledMatchesEager(t *testing.T) {
	dir := modelDir(t)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	b, s := testBackend(t)
	defer s.Free()

	m, err := Load(dir, b, s)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.FreeWeights()

	seq := make([]int32, 16)
	for i := range seq {
		seq[i] = int32(9707 + (i*37)%500)
	}
	const steps = 32
	const (
		maxLogitDiff = 3.0 // softcapped units; rounding-order spikes reach 2.5, a wrong state gives 5 or more
		clearGap     = 0.5 // eager top-2 gap above which the token must match
	)
	cap := float32(m.cfg.FinalLogitSoftcapping)

	prefill := func() (*llm.KVCache, int) {
		cache := llm.NewKVCache(m.CacheSlots(), s, b)
		ids, err := b.NewArrayFromInt32(seq, []int{1, len(seq)})
		if err != nil {
			t.Fatalf("ids: %v", err)
		}
		defer ids.Free()
		logits, err := m.ForwardPrefill(ids, len(seq), cache)
		if err != nil {
			t.Fatalf("prefill: %v", err)
		}
		return cache, argmax(logits)
	}

	eagerCache, tok := prefill()
	defer eagerCache.Free()
	compCache, tokC := prefill()
	defer compCache.Free()
	if tokC != tok {
		t.Fatalf("prefill argmax differs between runs: %d vs %d", tok, tokC)
	}
	if err := m.PrepareCompiledDecode(len(seq), steps, compCache); err != nil {
		t.Fatalf("PrepareCompiledDecode: %v", err)
	}
	defer m.ReleaseCompiledDecode()

	tokArr, err := b.NewArrayFromInt64([]int64{int64(tok)}, []int{1, 1})
	if err != nil {
		t.Fatalf("tok: %v", err)
	}
	defer tokArr.Free()
	got := []int{tok}
	for i := 0; i < steps; i++ {
		pos := len(seq) + i
		elog, err := m.decodeLogits(tok, pos, eagerCache)
		if err != nil {
			t.Fatalf("eager step %d: %v", i, err)
		}
		ev, err := elog.Float32Data()
		if err != nil {
			t.Fatalf("eager logits step %d: %v", i, err)
		}
		elog.Free()
		// decodeLogits returns the padded tensor; ForwardDecode truncates
		// its float output to the unpadded vocab, so do the same here.
		if n := m.cfg.UnpaddedVocabSize; n > 0 && n < len(ev) {
			ev = ev[:n]
		}
		for j := range ev {
			ev[j] = cap * float32(math.Tanh(float64(ev[j])/float64(cap)))
		}
		want, gap := top2Gap(ev)

		clog, err := compiledStepLogits(m, tokArr, pos)
		if err != nil {
			t.Fatalf("compiled step %d: %v", i, err)
		}
		cv, err := clog.Float32Data()
		if err != nil {
			t.Fatalf("compiled logits step %d: %v", i, err)
		}
		clog.Free()
		have, _ := top2Gap(cv)
		got = append(got, have)

		// Both paths return the unpadded vocab; a length mismatch means the
		// compiled body is emitting the checkpoint's pad rows again.
		if len(cv) != len(ev) {
			t.Fatalf("step %d: compiled logits have %d entries, eager %d (unpadded vocab)", i, len(cv), len(ev))
		}
		diff := 0.0
		for j := range ev {
			if d := math.Abs(float64(ev[j] - cv[j])); d > diff {
				diff = d
			}
		}
		if diff > maxLogitDiff {
			t.Fatalf("step %d: logits differ by up to %.3f (limit %.3f); eager top %d (gap %.3f), compiled top %d\ncompiled tokens %v",
				i, diff, maxLogitDiff, want, gap, have, got)
		}
		if gap >= clearGap && have != want {
			t.Fatalf("step %d: compiled %d != eager %d with a clear eager gap %.3f (logit diff %.3f)\ncompiled tokens %v",
				i, have, want, gap, diff, got)
		}

		// The next token is the eager argmax, so both paths see the same input.
		tok = want
		tokArr.Free()
		if tokArr, err = b.NewArrayFromInt64([]int64{int64(tok)}, []int{1, 1}); err != nil {
			t.Fatalf("tok: %v", err)
		}
	}
}

// compiledStepLogits runs one compiled step like ForwardDecodeCompiled but
// returns the softcapped logits instead of the argmax.
func compiledStepLogits(m *Model, tokenArr tensor.Array, pos int) (tensor.Array, error) {
	cd := m.cd
	posArr, err := m.b.NewArrayFromInt32([]int32{int32(pos)}, []int{1, 1})
	if err != nil {
		return nil, err
	}
	defer posArr.Free()
	ringArr, err := m.b.NewArrayFromInt32([]int32{int32(pos % cd.ringLen)}, []int{1, 1})
	if err != nil {
		return nil, err
	}
	defer ringArr.Free()

	inputs := make([]*mlx.Array, 0, compiledLeadIO+slotIO*len(cd.kBufs))
	inputs = append(inputs, tokenArr.(*mlx.Array), posArr.(*mlx.Array), ringArr.(*mlx.Array))
	for slot := range cd.kBufs {
		inputs = append(inputs, cd.kBufs[slot].(*mlx.Array), cd.vBufs[slot].(*mlx.Array))
		for _, w := range cd.convs[slot] {
			inputs = append(inputs, w.(*mlx.Array))
		}
	}
	outs, err := cd.closure.Apply(inputs)
	if err != nil {
		return nil, err
	}
	idx := 0
	for slot := range cd.kBufs {
		cd.kBufs[slot].Free()
		cd.vBufs[slot].Free()
		cd.kBufs[slot] = outs[idx]
		cd.vBufs[slot] = outs[idx+1]
		for w := range cd.convs[slot] {
			cd.convs[slot][w].Free()
			cd.convs[slot][w] = outs[idx+2+w]
		}
		idx += slotIO
	}
	return outs[idx], nil
}

// top2Gap returns the argmax and the lead over the runner-up.
func top2Gap(v []float32) (int, float32) {
	type kv struct {
		i int
		v float32
	}
	a := make([]kv, len(v))
	for i := range v {
		a[i] = kv{i, v[i]}
	}
	sort.Slice(a, func(i, j int) bool { return a[i].v > a[j].v })
	return a[0].i, a[0].v - a[1].v
}
