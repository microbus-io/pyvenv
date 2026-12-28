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
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRingWriter(t *testing.T) {
	dir := t.TempDir()
	r, err := newRingWriter(dir, "out", 10)
	if err != nil {
		t.Fatal(err)
	}
	write := func(s string) {
		t.Helper()
		n, err := r.Write([]byte(s))
		if n != len(s) || err != nil {
			t.Fatalf("Write(%q) = %d, %v, want %d, nil", s, n, err, len(s))
		}
	}
	for _, tc := range []struct{ in, tail string }{
		{"aaaaaa", "aaaaaa"},
		{"bbbb", "aaaaaabbbb"},
		{"c", "aaaaaabbbbc"},                        // the first file is full
		{"dddddddddd", "cdddddddddd"},               // the second one can't fit this
		{"0123456789ABCDE", "dddddddddd56789ABCDE"}, // larger than a file, so trimmed
	} {
		write(tc.in)
		if got := string(r.Tail()); got != tc.tail {
			t.Errorf("Tail after %q = %q, want %q", tc.in, got, tc.tail)
		}
	}

	// A rotation that the disk refuses loses output but is not reported, and is retried
	moved := filepath.Join(t.TempDir(), "moved")
	if err := os.Rename(dir, moved); err != nil {
		t.Fatal(err)
	}
	write("lost")
	if err := os.Rename(moved, dir); err != nil {
		t.Fatal(err)
	}
	write("kept")
	if got := string(r.Tail()); !strings.HasSuffix(got, "kept") {
		t.Errorf("Tail after a failed rotation = %q, want it to end with kept", got)
	}

	if err := r.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Write([]byte("x")); err == nil {
		t.Error("Write after Close succeeded, want an error")
	}
}
