package llm

import (
	"encoding/json"
	"os"
	"testing"
)

// TestOrderedJSONMatchesPython checks the ordered-JSON renderer against
// json.dumps output from Python (llm/testdata/json_ordered.json), which is
// what a Jinja tojson filter produces: key order, separators, escapes and
// number forms must all agree, since the model reads the result verbatim.
func TestOrderedJSONMatchesPython(t *testing.T) {
	data, err := os.ReadFile("testdata/json_ordered.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Src  string `json:"src"`
		Want string `json:"want"`
	}
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		v, err := parseOrderedJSON(c.Src)
		if err != nil {
			t.Errorf("parse %q: %v", c.Src, err)
			continue
		}
		if got := v.String(); got != c.Want {
			t.Errorf("render %q:\n got %q\nwant %q", c.Src, got, c.Want)
		}
	}
}

func TestOrderedJSONRejectsTrailingData(t *testing.T) {
	for _, bad := range []string{`{"a":1} x`, `1 2`, `[1,]`, `{"a"}`, ``} {
		if _, err := parseOrderedJSON(bad); err == nil {
			t.Errorf("parse %q: want error", bad)
		}
	}
}
