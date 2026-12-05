//go:build darwin && arm64 && cgo

package qwen4

import (
	"fmt"
	"os"
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// TestCompiledDecodeParityLive checks that the compiled step emits the same
// tokens as eager decode on the real model. Set SINTER_QWEN4_MODEL to the
// model directory.
func TestCompiledDecodeParityLive(t *testing.T) {
	dir := os.Getenv("SINTER_QWEN4_MODEL")
	if dir == "" {
		t.Skip("SINTER_QWEN4_MODEL not set")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	backend := tensor.DetectBackend()
	if backend == nil || !backend.Available() {
		t.Skip("no GPU backend available")
	}
	engCfg, err := llm.LoadConfig(dir + "/config.json")
	if err != nil {
		t.Fatal(err)
	}
	engCfg.ModelDir = dir
	arch, err := New(engCfg, backend)
	if err != nil {
		t.Fatal(err)
	}
	m := arch.(*Model)
	stream, err := m.b.DefaultStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Free()
	m.SetStream(stream)
	if err := m.InitWeights(dir+"/model.safetensors", stream); err != nil {
		t.Fatal(err)
	}
	defer m.FreeWeights()

	prompt := "The capital of France is"
	ids := m.tokenize(t, dir, prompt)
	const gen = 64

	eager, err := m.runEager(ids, gen)
	if err != nil {
		t.Fatal(err)
	}
	compiled, err := m.runCompiled(ids, gen)
	if err != nil {
		t.Fatal(err)
	}
	if len(eager) != len(compiled) {
		t.Fatalf("length: eager %d compiled %d", len(eager), len(compiled))
	}
	for i := range eager {
		if eager[i] != compiled[i] {
			t.Fatalf("token %d: eager %d compiled %d\neager:    %v\ncompiled: %v", i, eager[i], compiled[i], eager, compiled)
		}
	}
	t.Logf("parity over %d tokens: %v", gen, eager)
}

func (m *Model) tokenize(t *testing.T, dir, s string) []int {
	t.Helper()
	tok, err := llm.LoadTokenizer(dir + "/tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	return tok.Encode(s)
}

// prefill runs the prompt through the model and leaves it in the cache.
func (m *Model) prefill(ids []int, cache *llm.KVCache) error {
	arr, err := m.b.NewArrayFromInt64(toInt64(ids), []int{1, len(ids)})
	if err != nil {
		return fmt.Errorf("prefill ids: %w", err)
	}
	defer arr.Free()
	if _, err := m.ForwardPrefill(arr, len(ids), cache); err != nil {
		return fmt.Errorf("prefill: %w", err)
	}
	return nil
}

func toInt64(ids []int) []int64 {
	out := make([]int64, len(ids))
	for i, v := range ids {
		out[i] = int64(v)
	}
	return out
}

// runEager prefills then decodes greedily on the eager path.
func (m *Model) runEager(ids []int, gen int) ([]int, error) {
	cache := llm.NewKVCache(m.CacheSlots(), m.s, m.b)
	defer cache.Free()
	if err := m.prefill(ids, cache); err != nil {
		return nil, err
	}
	out := make([]int, 0, gen)
	next, err := m.ForwardDecodeArgmax(ids[len(ids)-1], len(ids), cache)
	if err != nil {
		return nil, err
	}
	for i := 0; i < gen; i++ {
		out = append(out, next)
		next, err = m.ForwardDecodeArgmax(next, len(ids)+i+1, cache)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// runCompiled prefills then decodes greedily through the compiled closure.
func (m *Model) runCompiled(ids []int, gen int) ([]int, error) {
	cache := llm.NewKVCache(m.CacheSlots(), m.s, m.b)
	defer cache.Free()
	if err := m.prefill(ids, cache); err != nil {
		return nil, err
	}
	if err := m.PrepareCompiledDecode(len(ids), gen+1, cache); err != nil {
		return nil, fmt.Errorf("prepare: %w", err)
	}
	defer m.ReleaseCompiledDecode()

	tok, err := m.b.NewArrayFromInt64([]int64{int64(ids[len(ids)-1])}, []int{1, 1})
	if err != nil {
		return nil, err
	}
	out := make([]int, 0, gen)
	for i := 0; i < gen; i++ {
		next, err := m.ForwardDecodeCompiled(tok, len(ids)+i)
		tok.Free()
		if err != nil {
			return nil, fmt.Errorf("step %d: %w", i, err)
		}
		data, err := next.Int64Data()
		next.Free()
		if err != nil {
			return nil, err
		}
		out = append(out, int(data[0]))
		tok, err = m.b.NewArrayFromInt64([]int64{data[0]}, []int{1, 1})
		if err != nil {
			return nil, err
		}
	}
	tok.Free()
	return out, nil
}
