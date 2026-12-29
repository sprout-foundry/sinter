//go:build cgo && darwin && arm64

package inkling2

import (
	"math"
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestCompiledDecodeGrowKeepsState grows the compiled buffers right after a
// prompt longer than the local window, then decodes: the logits must match a
// decode whose buffers were sized for the whole budget up front. Only the
// full-attention slots see past the window, so a grow that lost their
// history would move the logits well beyond rounding.
func TestCompiledDecodeGrowKeepsState(t *testing.T) {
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

	seq := make([]int32, 1500)
	for i := range seq {
		seq[i] = int32(9707 + (i*37)%500)
	}
	const steps, budget = 8, 4096

	decode := func(headroom int, grow bool) [][]float32 {
		saved := compiledHeadroom
		compiledHeadroom = headroom
		defer func() { compiledHeadroom = saved }()

		cache := llm.NewKVCache(m.CacheSlots(), s, b)
		defer cache.Free()
		ids, err := b.NewArrayFromInt32(seq, []int{1, len(seq)})
		if err != nil {
			t.Fatalf("ids: %v", err)
		}
		logits, err := m.ForwardPrefill(ids, len(seq), cache)
		ids.Free()
		if err != nil {
			t.Fatalf("prefill: %v", err)
		}
		tok := argmax(logits)
		if err := m.PrepareCompiledDecode(len(seq), budget, cache); err != nil {
			t.Fatalf("PrepareCompiledDecode: %v", err)
		}
		defer m.ReleaseCompiledDecode()
		if grow {
			before := m.cd.capacity
			if err := m.growCompiledDecode(before); err != nil {
				t.Fatalf("grow: %v", err)
			}
			if m.cd.capacity <= before {
				t.Fatalf("capacity %d did not grow past %d", m.cd.capacity, before)
			}
		}

		var out [][]float32
		for i := 0; i < steps; i++ {
			tokArr, err := b.NewArrayFromInt64([]int64{int64(tok)}, []int{1, 1})
			if err != nil {
				t.Fatalf("tok: %v", err)
			}
			clog, err := compiledStepLogits(m, tokArr, len(seq)+i)
			tokArr.Free()
			if err != nil {
				t.Fatalf("step %d: %v", i, err)
			}
			v, err := clog.Float32Data()
			clog.Free()
			if err != nil {
				t.Fatalf("logits step %d: %v", i, err)
			}
			out = append(out, v)
			tok, _ = top2Gap(v)
		}
		return out
	}

	whole := decode(1<<30, false)
	grown := decode(compiledHeadroom, true)
	for i := range whole {
		diff := 0.0
		for j := range whole[i] {
			diff = max(diff, math.Abs(float64(whole[i][j]-grown[i][j])))
		}
		if diff > 0.25 {
			t.Fatalf("step %d: logits after a grow differ by up to %.3f", i, diff)
		}
	}
}

// TestCompiledDecodeGrowIntoInt8 starts the compiled buffers below
// attnWideKeys, in fp16, and grows them past it, where the full-attention
// slots switch to int8: the logits must match a decode whose buffers were
// int8 from the start, which packs the same rows.
func TestCompiledDecodeGrowIntoInt8(t *testing.T) {
	if !compiledKVQ8 {
		t.Skip("int8 K/V is off")
	}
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

	seq := make([]int32, attnWideKeys-600)
	for i := range seq {
		seq[i] = int32(9707 + (i*37)%500)
	}
	const steps, budget = 6, 4096

	decode := func(headroom int, grow bool) [][]float32 {
		saved := compiledHeadroom
		defer func() { compiledHeadroom = saved }()
		compiledHeadroom = headroom

		cache := llm.NewKVCache(m.CacheSlots(), s, b)
		defer cache.Free()
		ids, err := b.NewArrayFromInt32(seq, []int{1, len(seq)})
		if err != nil {
			t.Fatalf("ids: %v", err)
		}
		logits, err := m.ForwardPrefill(ids, len(seq), cache)
		ids.Free()
		if err != nil {
			t.Fatalf("prefill: %v", err)
		}
		tok := argmax(logits)
		if err := m.PrepareCompiledDecode(len(seq), budget, cache); err != nil {
			t.Fatalf("PrepareCompiledDecode: %v", err)
		}
		defer m.ReleaseCompiledDecode()
		global := -1
		for slot, local := range m.cd.local {
			if !local {
				global = slot
				break
			}
		}
		if grow {
			if isKVQ8(m.cd.kBufs[global]) {
				t.Fatalf("capacity %d already int8", m.cd.capacity)
			}
			compiledHeadroom = 2048
			if err := m.growCompiledDecode(m.cd.capacity); err != nil {
				t.Fatalf("grow: %v", err)
			}
		}
		if !isKVQ8(m.cd.kBufs[global]) {
			t.Fatalf("capacity %d: full-attention slot is %v, want int8", m.cd.capacity, m.cd.kBufs[global].Dtype())
		}

		var out [][]float32
		for i := 0; i < steps; i++ {
			tokArr, err := b.NewArrayFromInt64([]int64{int64(tok)}, []int{1, 1})
			if err != nil {
				t.Fatalf("tok: %v", err)
			}
			clog, err := compiledStepLogits(m, tokArr, len(seq)+i)
			tokArr.Free()
			if err != nil {
				t.Fatalf("step %d: %v", i, err)
			}
			v, err := clog.Float32Data()
			clog.Free()
			if err != nil {
				t.Fatalf("logits step %d: %v", i, err)
			}
			out = append(out, v)
			tok, _ = top2Gap(v)
		}
		return out
	}

	whole := decode(1<<30, false)
	grown := decode(256, true)
	for i := range whole {
		diff := 0.0
		for j := range whole[i] {
			diff = max(diff, math.Abs(float64(whole[i][j]-grown[i][j])))
		}
		if diff > 0.25 {
			t.Fatalf("step %d: logits after a grow into int8 differ by up to %.3f", i, diff)
		}
	}
}
