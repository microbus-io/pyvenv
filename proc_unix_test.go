//go:build unix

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
	"context"
	"strings"
	"syscall"
	"testing"
	"time"
)

// TestCall_WorkerNotReading asserts Call returns although the worker is not reading and its args are more
// than the pipe holds, and that the call completes once the worker reads again.
func TestCall_WorkerNotReading(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{"def size(args): return len(args)\n"}})
	if err := v.cmd.Process.Signal(syscall.SIGSTOP); err != nil {
		t.Fatal(err)
	}
	const size = 4 << 20
	called := make(chan string, 1)
	go func() {
		callID, err := v.Call(context.Background(), "size", strings.Repeat("x", size))
		if err != nil {
			t.Errorf("Call: %v", err)
		}
		called <- callID
	}()
	var callID string
	select {
	case callID = <-called:
	case <-time.After(5 * time.Second):
		t.Error("Call blocked on a worker that is not reading")
	}
	if err := v.cmd.Process.Signal(syscall.SIGCONT); err != nil {
		t.Fatal(err)
	}
	if t.Failed() {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	var out int
	if err := v.Await(ctx, callID, &out); err != nil || out != size {
		t.Errorf("Await = %d, %v, want %d", out, err, size)
	}
}
