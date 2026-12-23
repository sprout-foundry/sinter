//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package llm

import (
	"testing"

	"github.com/sprout-foundry/sinter/tensor"
)

type fakeWiredBackend struct {
	tensor.Backend
	maxWorkingSet uint64
	wired         []uint64
}

func (f *fakeWiredBackend) SetWiredLimit(bytes uint64) error {
	f.wired = append(f.wired, bytes)
	return nil
}

func (f *fakeWiredBackend) MaxWorkingSetSize() uint64 { return f.maxWorkingSet }

func TestApplyWiredLimit(t *testing.T) {
	const gb = 1 << 30
	cases := []struct {
		name          string
		env           string
		active, maxWS uint64
		want          []uint64
	}{
		{"capped by working set", "", 54 * gb, 48 * gb, []uint64{48 * gb}},
		{"capped by active limit", "", 6 * gb, 10 * gb, []uint64{6 * gb}},
		{"working set unknown", "", 54 * gb, 0, nil},
		{"disabled", "0", 54 * gb, 48 * gb, nil},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Setenv("SINTER_WIRED_LIMIT", c.env)
			b := &fakeWiredBackend{maxWorkingSet: c.maxWS}
			if err := applyWiredLimit(b, c.active); err != nil {
				t.Fatal(err)
			}
			if len(b.wired) != len(c.want) || (len(c.want) == 1 && b.wired[0] != c.want[0]) {
				t.Fatalf("wired limits set = %v, want %v", b.wired, c.want)
			}
		})
	}
}
