package llm

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
)

// This file renders JSON the way a Jinja `tojson` filter does in the
// reference chat templates: object keys in their original order, `", "`
// between items and `": "` after keys, `<`, `>`, `&` and non-ASCII left
// as written. Go's encoder sorts map keys, compacts separators and escapes
// HTML, and the model then reads a tool schema it was never trained on.

// jsonValue is decoded JSON that keeps object key order.
type jsonValue struct {
	kind   byte // 'o', 'a', 'n', 's', 'b', 'z'
	fields []jsonField
	items  []jsonValue
	num    json.Number
	str    string
}

type jsonField struct {
	key   string
	value jsonValue
}

// parseOrderedJSON decodes one JSON value, keeping object key order and
// the source text of numbers.
func parseOrderedJSON(data string) (jsonValue, error) {
	dec := json.NewDecoder(strings.NewReader(data))
	dec.UseNumber()
	v, err := readJSONValue(dec)
	if err != nil {
		return jsonValue{}, err
	}
	if _, err := dec.Token(); err != io.EOF {
		return jsonValue{}, fmt.Errorf("unexpected data after JSON value")
	}
	return v, nil
}

func readJSONValue(dec *json.Decoder) (jsonValue, error) {
	tok, err := dec.Token()
	if err != nil {
		return jsonValue{}, err
	}
	switch t := tok.(type) {
	case json.Delim:
		if t == '{' {
			return readJSONObject(dec)
		}
		if t == '[' {
			return readJSONArray(dec)
		}
		return jsonValue{}, fmt.Errorf("unexpected delimiter %q", t)
	case string:
		return jsonValue{kind: 's', str: t}, nil
	case json.Number:
		return jsonValue{kind: 'n', num: t}, nil
	case bool:
		return jsonValue{kind: 'b', str: fmt.Sprint(t)}, nil
	case nil:
		return jsonValue{kind: 'z'}, nil
	}
	return jsonValue{}, fmt.Errorf("unexpected token %v", tok)
}

func readJSONObject(dec *json.Decoder) (jsonValue, error) {
	v := jsonValue{kind: 'o'}
	for dec.More() {
		keyTok, err := dec.Token()
		if err != nil {
			return jsonValue{}, err
		}
		key, ok := keyTok.(string)
		if !ok {
			return jsonValue{}, fmt.Errorf("object key is %v, not a string", keyTok)
		}
		val, err := readJSONValue(dec)
		if err != nil {
			return jsonValue{}, err
		}
		replaced := false
		for i := range v.fields {
			if v.fields[i].key == key {
				v.fields[i].value = val
				replaced = true
				break
			}
		}
		if !replaced {
			v.fields = append(v.fields, jsonField{key: key, value: val})
		}
	}
	if _, err := dec.Token(); err != nil { // '}'
		return jsonValue{}, err
	}
	return v, nil
}

func readJSONArray(dec *json.Decoder) (jsonValue, error) {
	v := jsonValue{kind: 'a'}
	for dec.More() {
		item, err := readJSONValue(dec)
		if err != nil {
			return jsonValue{}, err
		}
		v.items = append(v.items, item)
	}
	if _, err := dec.Token(); err != nil { // ']'
		return jsonValue{}, err
	}
	return v, nil
}

// String renders v the way the reference templates' tojson does.
func (v jsonValue) String() string {
	var sb strings.Builder
	v.write(&sb)
	return sb.String()
}

func (v jsonValue) write(sb *strings.Builder) {
	switch v.kind {
	case 'o':
		sb.WriteByte('{')
		for i, f := range v.fields {
			if i > 0 {
				sb.WriteString(", ")
			}
			writeJSONString(sb, f.key)
			sb.WriteString(": ")
			f.value.write(sb)
		}
		sb.WriteByte('}')
	case 'a':
		sb.WriteByte('[')
		for i, item := range v.items {
			if i > 0 {
				sb.WriteString(", ")
			}
			item.write(sb)
		}
		sb.WriteByte(']')
	case 'n':
		sb.WriteString(pyJSONNumber(v.num))
	case 's':
		writeJSONString(sb, v.str)
	case 'b':
		sb.WriteString(v.str)
	case 'z':
		sb.WriteString("null")
	}
}

// pyJSONNumber renders a JSON number as Python's json does. An integer
// (no fraction or exponent in the source) stays exact at any size. A
// float takes repr's shortest round-trip digits, keeps a trailing .0
// when it is whole and below 1e16, and switches to an exponent outside
// that range, zero-padded to two places.
func pyJSONNumber(n json.Number) string {
	s := n.String()
	if !strings.ContainsAny(s, ".eE") {
		if s == "-0" {
			return "0" // Python's int("-0") is 0
		}
		return s
	}
	f, err := n.Float64()
	if err != nil {
		return s
	}
	if math.IsInf(f, 0) {
		return s
	}
	if f == math.Trunc(f) && math.Abs(f) < 1e16 {
		if math.Signbit(f) {
			return "-0.0"
		}
		return strconv.FormatInt(int64(f), 10) + ".0"
	}
	return strconv.FormatFloat(f, 'g', -1, 64)
}

// writeJSONString quotes s as Python's json module does with
// ensure_ascii=False: the two mandatory escapes, the five short control
// forms and \uXXXX for the rest; every other character, non-ASCII
// included, is written as is. That is what the reference templates' tojson
// produces (verified against transformers' render of Qwen4's template).
func writeJSONString(sb *strings.Builder, s string) {
	sb.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			sb.WriteString(`\"`)
		case '\\':
			sb.WriteString(`\\`)
		case '\n':
			sb.WriteString(`\n`)
		case '\r':
			sb.WriteString(`\r`)
		case '\t':
			sb.WriteString(`\t`)
		case '\b':
			sb.WriteString(`\b`)
		case '\f':
			sb.WriteString(`\f`)
		default:
			if r < 0x20 {
				fmt.Fprintf(sb, `\u%04x`, r)
			} else {
				sb.WriteRune(r)
			}
		}
	}
	sb.WriteByte('"')
}
