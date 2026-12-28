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
	"math"
	"strconv"
	"strings"
	"sync"
)

// Frame types crossing the bridge. Mirrored in worker.py.
const (
	frameDefine   = "define"
	frameCall     = "call"
	frameReady    = "ready"
	frameCallDone = "call_done"
	frameError    = "error"
)

// callFrame is the frame that Call sends. The type and callID go first, in this order, and the args last:
// worker.py relies on it to tell which call to fail when it can't decode the args.
type callFrame struct {
	Type   string `json:"type"`
	CallID string `json:"callID"`
	Func   string `json:"func"`
	Args   any    `json:"args"`
}

// encodeFrame encodes obj as one length-prefixed JSON frame.
func encodeFrame(obj any) ([]byte, error) {
	body, err := json.Marshal(obj, jsonv1.FormatDurationAsNano(true))
	if err != nil {
		return nil, fmt.Errorf("marshal frame: %w", err)
	}
	if uint64(len(body)) > math.MaxUint32 {
		return nil, fmt.Errorf("a frame of %d bytes is too large", len(body))
	}
	frame := binary.BigEndian.AppendUint32(make([]byte, 0, 4+len(body)), uint32(len(body)))
	return append(frame, body...), nil
}

// frameQueue holds the frames on their way to one worker. A single goroutine writes them out, so pushing
// a frame never waits for the worker to read, which it can't do while Python code holds the GIL, and
// frames never interleave on the wire.
type frameQueue struct {
	mu     sync.Mutex
	frames [][]byte
	err    error         // set by close, and returned by push from then on
	wake   chan struct{} // capacity 1
}

func newFrameQueue() *frameQueue {
	return &frameQueue{wake: make(chan struct{}, 1)}
}

// push queues a frame, or returns the error that the queue was closed with.
func (q *frameQueue) push(frame []byte) error {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.err != nil {
		return q.err
	}
	q.frames = append(q.frames, frame)
	q.signal()
	return nil
}

// close drops the queued frames and makes push return err. Only the first close counts.
func (q *frameQueue) close(err error) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.err == nil {
		q.err = err
	}
	q.frames = nil
	q.signal()
}

func (q *frameQueue) signal() {
	select {
	case q.wake <- struct{}{}:
	default:
	}
}

// writeTo writes the frames to w as they are queued, until the queue is closed or a write fails.
func (q *frameQueue) writeTo(w io.Writer) error {
	for {
		q.mu.Lock()
		frames, closed := q.frames, q.err != nil
		q.frames = nil
		q.mu.Unlock()
		if closed {
			return nil
		}
		for i, frame := range frames {
			frames[i] = nil // not to hold on to a large one until the whole batch is written
			if _, err := w.Write(frame); err != nil {
				return fmt.Errorf("write frame: %w", err)
			}
		}
		if len(frames) == 0 {
			<-q.wake
		}
	}
}

// inboundFrame is a frame the worker sends. The result stays as the worker wrote it, so that integers
// beyond 2^53 reach the caller's type exactly.
type inboundFrame struct {
	Type         string         `json:"type"`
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
// A whole number within the range of the Go integers is written with its exact digits.
// Integer literals are left verbatim, as is a literal beyond the range of a float64. An empty value is
// null. When an object repeats a name, as Python writes {1: "a", "1": "b"}, only the last value is kept.
func normalizeFloats(value jsontext.Value) (jsontext.Value, error) {
	out, err := rewriteFloats(value)
	if errors.Is(err, jsontext.ErrDuplicateName) {
		dec := jsontext.NewDecoder(bytes.NewReader(value), jsontext.AllowDuplicateNames(true))
		value, err = appendUniqueNames(make([]byte, 0, len(value)), dec)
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
			if strings.ContainsAny(raw, ".eE") {
				f, err := strconv.ParseFloat(raw, 64)
				if err == nil && f == math.Trunc(f) && math.Abs(f) < 1<<64 {
					// All the digits: the shortest form that Float writes ends in zeros beyond 2^53, which
					// is the same float64 but another integer
					err = enc.WriteValue(strconv.AppendFloat(nil, f, 'f', 0, 64))
					if err != nil {
						return nil, err
					}
					continue
				}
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

// appendUniqueNames reads the next value from dec and appends it to dst, keeping only the last value of a name
// that an object repeats. The decoder must allow duplicate names. Decoding with duplicates allowed is not a
// substitute, because it merges the values of a repeated name when they are objects.
//
// The whole value goes into one buffer, in which an object with a repeated name is compacted in place, so
// that nesting doesn't multiply the memory it takes.
func appendUniqueNames(dst []byte, dec *jsontext.Decoder) ([]byte, error) {
	kind := dec.PeekKind()
	if kind != '{' && kind != '[' {
		value, err := dec.ReadValue()
		return append(dst, value...), err
	}
	_, err := dec.ReadToken()
	if err != nil {
		return nil, err
	}
	dst = append(dst, byte(kind))
	type member struct {
		name       string
		start, end int // of the name and value in dst
	}
	var members []member
	base := len(dst)
	for dec.PeekKind() != '}' && dec.PeekKind() != ']' {
		if len(dst) > base {
			dst = append(dst, ',')
		}
		m := member{start: len(dst)}
		if kind == '{' {
			tok, err := dec.ReadToken()
			if err != nil {
				return nil, err
			}
			m.name = tok.String()
			dst, err = jsontext.AppendQuote(dst, m.name)
			if err != nil {
				return nil, err
			}
			dst = append(dst, ':')
		}
		dst, err = appendUniqueNames(dst, dec)
		if err != nil {
			return nil, err
		}
		if kind == '{' {
			m.end = len(dst)
			members = append(members, m)
		}
	}
	end, err := dec.ReadToken()
	if err != nil {
		return nil, err
	}
	endKind := byte(end.Kind())

	last := make(map[string]int, len(members))
	for i, m := range members {
		last[m.name] = i
	}
	if len(last) < len(members) {
		n := base
		for i, m := range members {
			if last[m.name] != i {
				continue
			}
			if n > base {
				dst[n] = ','
				n++
			}
			n += copy(dst[n:], dst[m.start:m.end])
		}
		dst = dst[:n]
	}
	return append(dst, endKind), nil
}
