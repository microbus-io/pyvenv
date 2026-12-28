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
	ctx := testCtx(t, 10*time.Second)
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
	v := newVenv(t, Config{PythonInterpreter: interp})
	ctx := testCtx(t, time.Second)
	began := time.Now()
	err := v.Start(ctx)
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

// TestCall_AfterSignal asserts the worker outlives the signals that ask the Go program to stop, which reach it too:
// SIGINT from a Ctrl-C in the terminal, and SIGTERM from a supervisor that signals every process of a service.
func TestCall_AfterSignal(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{"import time\ndef nap(args):\n    time.sleep(1)\n    return 1\n"}})
	ctx := testCtx(t, 10*time.Second)
	callID, err := v.Call(ctx, "nap", nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, sig := range []os.Signal{syscall.SIGINT, syscall.SIGTERM} {
		if err := v.worker.cmd.Process.Signal(sig); err != nil {
			t.Fatal(err)
		}
	}
	if err := v.Await(ctx, callID, nil); err != nil {
		t.Errorf("call in progress: %v", err)
	}
	if err := v.CallAndAwait(ctx, "nap", nil, nil); err != nil {
		t.Errorf("next call: %v", err)
	}
	if !v.Ready() {
		t.Error("Ready = false after the signals")
	}
}
