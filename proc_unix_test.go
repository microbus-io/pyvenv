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
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// TestCall_WorkerNotReading asserts Call returns although the worker is not reading and its args are more
// than the pipe holds, and that the call completes once the worker reads again.
func TestCall_WorkerNotReading(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{"def size(args): return len(args)\n"}})
	if err := v.worker.cmd.Process.Signal(syscall.SIGSTOP); err != nil {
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
	if err := v.worker.cmd.Process.Signal(syscall.SIGCONT); err != nil {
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

// TestStart_CtxEndsSubprocesses asserts the end of ctx stops the subprocesses of the venv creation too,
// rather than leaving Start to wait for them.
func TestStart_CtxEndsSubprocesses(t *testing.T) {
	dir := t.TempDir()
	pidPath := filepath.Join(dir, "pid")
	interp := filepath.Join(dir, "python-slow")
	script := "#!/bin/sh\nsleep 30 &\necho $! > " + pidPath + "\nwait\n"
	if err := os.WriteFile(interp, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	v, err := New(Config{PythonInterpreter: interp})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer v.Close(context.Background())
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	began := time.Now()
	err = v.Start(ctx)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("Start = %v, want DeadlineExceeded", err)
	}
	if took := time.Since(began); took > 10*time.Second {
		t.Errorf("Start took %v with a ctx of 1s", took)
	}
	pidText, err := os.ReadFile(pidPath)
	if err != nil {
		t.Fatal(err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(pidText)))
	if err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for syscall.Kill(pid, 0) == nil {
		if time.Now().After(deadline) {
			t.Fatalf("subprocess %d is still running", pid)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// TestCall_AfterInterrupt asserts the worker outlives a SIGINT, which a Ctrl-C in the terminal sends to it
// as well as to the Go program.
func TestCall_AfterInterrupt(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{"import time\ndef nap(args):\n    time.sleep(1)\n    return 1\n"}})
	if err := v.worker.cmd.Process.Signal(syscall.SIGINT); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := v.CallAndAwait(ctx, "nap", nil, nil); err != nil {
		t.Errorf("call after SIGINT: %v", err)
	}
	if !v.Ready() {
		t.Error("Ready = false after SIGINT")
	}
}
