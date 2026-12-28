/*
Copyright (c) 2026 Microbus LLC and various contributors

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
	"bufio"
	"bytes"
	"encoding/binary"
	jsonv1 "encoding/json"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"strconv"
)

// Frame types crossing the bridge. Mirrored in worker.py.
const (
	frameDefine   = "define"
	frameCall     = "call"
	frameReady    = "ready"
	frameOpDone   = "op_done"
	frameCallDone = "call_done"
	frameError    = "error"
)

// writeFrame encodes obj as one length-prefixed JSON frame on w. The caller is responsible for
// serializing concurrent writes so the (4-byte header, body) pair stays atomic on the wire.
func writeFrame(w io.Writer, obj map[string]any) error {
	body, err := json.Marshal(obj, jsonv1.FormatDurationAsNano(true))
	if err != nil {
		return fmt.Errorf("marshal frame: %w", err)
	}
	var header [4]byte
	binary.BigEndian.PutUint32(header[:], uint32(len(body)))
	if _, err := w.Write(header[:]); err != nil {
		return fmt.Errorf("write frame header: %w", err)
	}
	if _, err := w.Write(body); err != nil {
		return fmt.Errorf("write frame body: %w", err)
	}
	return nil
}

// inboundFrame is a frame the worker sends. The result stays as the worker wrote it, so that integers
// beyond 2^53 reach the caller's type exactly.
type inboundFrame struct {
	Type         string         `json:"type"`
	OpID         string         `json:"opID"`
	CallID       string         `json:"callID"`
	OK           bool           `json:"ok"`
	ErrorMessage string         `json:"errorMessage"`
	ErrorType    string         `json:"errorType"`
	Traceback    string         `json:"traceback"`
	Result       jsontext.Value `json:"result"`

	// decodeErr is set when the frame could not be decoded in full. The fields ahead of the failure are set.
	decodeErr error
}

// readFrames pulls length-prefixed JSON frames from r and hands each to onFrame until r reports
// EOF or another error. Returns the terminating error (nil on clean EOF). A frame that cannot be decoded in
// full, such as one whose result is nested too deeply, is handed over with its decodeErr set. The worker
// writes the result last, so the callID of such a frame is known and its call can be failed.
func readFrames(r io.Reader, onFrame func(*inboundFrame)) error {
	br := bufio.NewReader(r)
	for {
		var header [4]byte
		if _, err := io.ReadFull(br, header[:]); err != nil {
			if err == io.EOF || err == io.ErrUnexpectedEOF {
				return nil
			}
			return err
		}
		n := binary.BigEndian.Uint32(header[:])
		body := make([]byte, n)
		if _, err := io.ReadFull(br, body); err != nil {
			return err
		}
		// Invalid UTF-8 in a result must not drop the frame, which would leave its caller waiting:
		// normalizeFloats reads the result strictly and fails the call instead.
		var frame inboundFrame
		frame.decodeErr = json.Unmarshal(body, &frame, jsontext.AllowInvalidUTF8(true), jsontext.AllowDuplicateNames(true))
		onFrame(&frame)
	}
}

// normalizeFloats rewrites the number literals with a fraction or an exponent in a JSON value as Go
// writes a float64, so that a Python 3.0 becomes 3 and can still be unmarshaled into a Go integer field.
// Integer literals are left verbatim, as is a literal beyond the range of a float64. An empty value is
// null. When an object repeats a name, as Python writes {1: "a", "1": "b"}, only the last value is kept.
func normalizeFloats(value jsontext.Value) (jsontext.Value, error) {
	out, err := rewriteFloats(value)
	if errors.Is(err, jsontext.ErrDuplicateName) {
		value, err = dropDuplicateNames(jsontext.NewDecoder(bytes.NewReader(value), jsontext.AllowDuplicateNames(true)))
		if err != nil {
			return nil, err
		}
		out, err = rewriteFloats(value)
	}
	return out, err
}

// rewriteFloats is the pass of normalizeFloats over the numbers. It refuses duplicate names.
func rewriteFloats(value jsontext.Value) (jsontext.Value, error) {
	if len(value) == 0 {
		return jsontext.Value("null"), nil
	}
	dec := jsontext.NewDecoder(bytes.NewReader(value))
	var out bytes.Buffer
	enc := jsontext.NewEncoder(&out)
	for {
		tok, err := dec.ReadToken()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		if tok.Kind() == '0' {
			raw := tok.String()
			if bytes.ContainsAny([]byte(raw), ".eE") {
				f, err := strconv.ParseFloat(raw, 64)
				if err == nil {
					tok = jsontext.Float(f)
				}
			}
		}
		err = enc.WriteToken(tok)
		if err != nil {
			return nil, err
		}
	}
	return bytes.TrimSuffix(out.Bytes(), []byte("\n")), nil
}

// dropDuplicateNames reads the next value from dec, keeping only the last value of a name that an object
// repeats. The decoder must allow duplicate names. Decoding with duplicates allowed is not a substitute,
// because it merges the values of a repeated name when they are objects.
func dropDuplicateNames(dec *jsontext.Decoder) (jsontext.Value, error) {
	kind := dec.PeekKind()
	if kind != '{' && kind != '[' {
		value, err := dec.ReadValue()
		return value.Clone(), err
	}
	_, err := dec.ReadToken()
	if err != nil {
		return nil, err
	}
	var names []string
	members := map[string]jsontext.Value{}
	out := jsontext.Value{byte(kind)}
	for dec.PeekKind() != '}' && dec.PeekKind() != ']' {
		if kind == '[' {
			elem, err := dropDuplicateNames(dec)
			if err != nil {
				return nil, err
			}
			if len(out) > 1 {
				out = append(out, ',')
			}
			out = append(out, elem...)
			continue
		}
		tok, err := dec.ReadToken()
		if err != nil {
			return nil, err
		}
		name := tok.String()
		member, err := dropDuplicateNames(dec)
		if err != nil {
			return nil, err
		}
		if _, ok := members[name]; !ok {
			names = append(names, name)
		}
		members[name] = member
	}
	end, err := dec.ReadToken()
	if err != nil {
		return nil, err
	}
	endKind := end.Kind()
	for i, name := range names {
		if i > 0 {
			out = append(out, ',')
		}
		out, err = jsontext.AppendQuote(out, name)
		if err != nil {
			return nil, err
		}
		out = append(out, ':')
		out = append(out, members[name]...)
	}
	return append(out, byte(endKind)), nil
}
