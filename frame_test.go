/*
Copyright (c) 2023-2026 Microbus LLC and various contributors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

	http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package pyvenv

import (
	"bytes"
	"encoding/binary"
	"encoding/json/jsontext"
	"runtime"
	"strings"
	"testing"
)

func TestNormalizeFloats(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{``, `null`},
		{`null`, `null`},
		{`3.0`, `3`},
		{`{"a": 3.0, "b": [1e3, 1.5, 2E-7, 9007199254740993], "c": "3.0"}`, `{"a":3,"b":[1000,1.5,2e-7,9007199254740993],"c":"3.0"}`},
		{`18446744073709551615`, `18446744073709551615`},
		{`1e400`, `1e400`},
		{`[1.152921504606847e+18, -9.223372036854775808e18, 1e21]`, `[1152921504606846976,-9223372036854775808,1e+21]`},
		{`[{"x": -0.0}]`, `[{"x":-0}]`},
		{`{"1": "a", "2": 2.0, "1": "b"}`, `{"2":2,"1":"b"}`},
		{`{"a": 1, "b": {"c": 1, "c": 2}, "a": 3, "d": 4, "a": 5, "e": 6}`, `{"b":{"c":2},"d":4,"a":5,"e":6}`},
		{`{"a": 1, "\u0061": 2}`, `{"a":2}`},
		{`[[], {}, {"a": {"x": 1}, "a": {"y": [1.0, 9007199254740993]}}]`, `[[],{},{"a":{"y":[1,9007199254740993]}}]`},
	}
	for _, tc := range cases {
		got, err := normalizeFloats(jsontext.Value(tc.in))
		if err != nil {
			t.Errorf("normalizeFloats(%s): %v", tc.in, err)
			continue
		}
		if string(got) != tc.want {
			t.Errorf("normalizeFloats(%s) = %s, want %s", tc.in, got, tc.want)
		}
	}

	// A lone surrogate, as Python's json.dumps escapes one, and invalid UTF-8 are refused
	for _, in := range []string{`{"s": "\ud800"}`, `{"a": 1, "a": "\ud800"}`, "{\"s\": \"\xff\"}"} {
		_, err := normalizeFloats(jsontext.Value(in))
		if err == nil {
			t.Errorf("normalizeFloats(%q) succeeded, want an error", in)
		}
	}
}

func TestReadFrames_InvalidResultKeepsFrame(t *testing.T) {
	var stream bytes.Buffer
	for _, body := range []string{
		`not json`,
		`{"type": "call_done", "callID": "a", "ok": true, "result": {"s": "\ud800"}}`,
		"{\"type\": \"call_done\", \"callID\": \"b\", \"ok\": true, \"result\": \"\xff\"}",
		`{"type": "call_done", "callID": "c", "ok": true, "result": 3.0, "extra": 1}`,
		`{"type": "call_done", "callID": "d", "ok": true, "result": ` + strings.Repeat("[", 20000) + strings.Repeat("]", 20000) + `}`,
	} {
		var header [4]byte
		binary.BigEndian.PutUint32(header[:], uint32(len(body)))
		stream.Write(header[:])
		stream.WriteString(body)
	}
	var ids, malformed []string
	err := readFrames(&stream, func(f *inboundFrame) {
		if f.decodeErr != nil {
			malformed = append(malformed, f.Type+":"+f.CallID)
			return
		}
		ids = append(ids, f.CallID)
	})
	if err != nil {
		t.Fatalf("readFrames: %v", err)
	}
	if len(ids) != 3 || ids[0] != "a" || ids[1] != "b" || ids[2] != "c" {
		t.Errorf("frames = %v, want [a b c]", ids)
	}
	if len(malformed) != 2 || malformed[0] != ":" || malformed[1] != "call_done:d" {
		t.Errorf("malformed frames = %q, want an unidentified one and call_done:d", malformed)
	}
}

// TestNormalizeFloats_DuplicateNameAllocs asserts a duplicate name doesn't multiply the memory that a nested
// result takes.
func TestNormalizeFloats_DuplicateNameAllocs(t *testing.T) {
	const depth = 160
	nest := func(inner string) jsontext.Value {
		return jsontext.Value(strings.Repeat(`{"a":[`, depth) + inner + strings.Repeat(`]}`, depth))
	}
	allocated := func(value jsontext.Value) uint64 {
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		_, err := normalizeFloats(value)
		runtime.ReadMemStats(&after)
		if err != nil {
			t.Fatal(err)
		}
		return after.TotalAlloc - before.TotalAlloc
	}
	filler := `"` + strings.Repeat("x", 512<<10) + `"`
	without := allocated(nest(`{"k":1,"l":` + filler + `}`))
	with := allocated(nest(`{"k":1,"k":2,"l":` + filler + `}`))
	if with > 5*without {
		t.Errorf("allocated %d bytes with a duplicate name and %d without", with, without)
	}
}
