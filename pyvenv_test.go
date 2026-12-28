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
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"log"
	"math"
	"math/big"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// requirePython3 skips the test unless a `python3 -m venv --help` invocation succeeds, so the suite stays green
// on minimal images (e.g. debian-slim without python3-venv).
func requirePython3(t *testing.T) {
	t.Helper()
	if err := exec.Command("python3", "-I", "-m", "venv", "--help").Run(); err != nil {
		t.Skip("python3 venv not available:", err)
	}
}

// newVenv returns a Venv that is not started and that is closed when the test ends.
func newVenv(t *testing.T, cfg Config) *Venv {
	t.Helper()
	v, err := New(cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(func() { _ = v.Close(context.Background()) })
	return v
}

// startVenv returns a started Venv that is closed when the test ends. It skips the test if there is no
// Python to run it.
func startVenv(t *testing.T, cfg Config) *Venv {
	t.Helper()
	requirePython3(t)
	v := newVenv(t, cfg)
	if err := v.Start(testCtx(t, 60*time.Second)); err != nil {
		t.Fatalf("Start: %v", err)
	}
	return v
}

// testCtx returns a ctx that ends after the timeout, or with the test.
func testCtx(t *testing.T, timeout time.Duration) context.Context {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	t.Cleanup(cancel)
	return ctx
}

func TestNew_Defaults(t *testing.T) {
	t.Parallel()
	v := newVenv(t, Config{})

	if v.cfg.PythonInterpreter != "python3" {
		t.Errorf("PythonInterpreter default = %q, want python3", v.cfg.PythonInterpreter)
	}
	if v.cfg.MaxWorkers != 1 {
		t.Errorf("MaxWorkers default = %d, want 1", v.cfg.MaxWorkers)
	}
	if v.cfg.OutputBufferKB != 256 {
		t.Errorf("OutputBufferKB default = %d, want 256", v.cfg.OutputBufferKB)
	}
	if v.cfg.ResultCacheTTL != 15*time.Minute {
		t.Errorf("ResultCacheTTL default = %v, want 15m", v.cfg.ResultCacheTTL)
	}
}

// TestCall_NotReady asserts Call returns ErrNotReady before Start.
func TestCall_NotReady(t *testing.T) {
	t.Parallel()
	v, _ := New(Config{})
	defer v.Close(context.Background())
	_, err := v.Call(context.Background(), "anyfunc", nil)
	if !errors.Is(err, ErrNotReady) {
		t.Errorf("Call before Start: got %v, want ErrNotReady", err)
	}
}

// TestCall_AfterClose asserts Call returns ErrClosed after Close.
func TestCall_AfterClose(t *testing.T) {
	t.Parallel()
	v, _ := New(Config{})
	_ = v.Close(context.Background())
	_, err := v.Call(context.Background(), "anyfunc", nil)
	if !errors.Is(err, ErrClosed) {
		t.Errorf("Call after Close: got %v, want ErrClosed", err)
	}
}

// TestAwait_Unknown asserts Await on a never-issued callID returns ErrUnknown.
func TestAwait_Unknown(t *testing.T) {
	t.Parallel()
	v, _ := New(Config{})
	defer v.Close(context.Background())
	err := v.Await(context.Background(), "no-such-id", nil)
	if !errors.Is(err, ErrUnknown) {
		t.Errorf("Await on unknown callID: got %v, want ErrUnknown", err)
	}
}

// TestResult_Unknown asserts Result on a never-issued callID returns (false, ErrUnknown).
func TestResult_Unknown(t *testing.T) {
	t.Parallel()
	v, _ := New(Config{})
	defer v.Close(context.Background())
	ready, err := v.Result(context.Background(), "no-such-id", nil)
	if ready {
		t.Error("Result on unknown callID: ready=true, want false")
	}
	if !errors.Is(err, ErrUnknown) {
		t.Errorf("Result on unknown callID: got %v, want ErrUnknown", err)
	}
}

// TestPoll_Unknown asserts Poll on a never-issued callID returns (false, ErrUnknown).
func TestPoll_Unknown(t *testing.T) {
	t.Parallel()
	v, _ := New(Config{})
	defer v.Close(context.Background())
	done, err := v.Poll(context.Background(), "no-such-id", nil)
	if done {
		t.Error("Poll on unknown callID: done=true, want false")
	}
	if !errors.Is(err, ErrUnknown) {
		t.Errorf("Poll on unknown callID: got %v, want ErrUnknown", err)
	}
}

// TestClose_Idempotent asserts a second Close is a no-op.
func TestClose_Idempotent(t *testing.T) {
	t.Parallel()
	v, _ := New(Config{})
	if err := v.Close(context.Background()); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := v.Close(context.Background()); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}

// TestCallAndAwait_NoRequirements covers the happy path with no pip install: spawn a venv,
// load a trivial function, CallAndAwait it, get the result back.
func TestCallAndAwait_NoRequirements(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{
			`def echo(args):
    return {"echoed": args.get("text", "")}
`,
		},
	})
	ctx := testCtx(t, 60*time.Second)
	if !v.Ready() {
		t.Fatal("Ready() = false after successful Start")
	}

	var out struct {
		Echoed string `json:"echoed"`
	}
	err := v.CallAndAwait(ctx, "echo", map[string]any{"text": "hello"}, &out)
	if err != nil {
		t.Fatalf("CallAndAwait: %v", err)
	}
	if out.Echoed != "hello" {
		t.Errorf("CallAndAwait result = %q, want %q", out.Echoed, "hello")
	}
}

// TestCall_Await_Split exercises the split API: Call returns a callID, a separate goroutine
// (or the same one) then Awaits using that callID.
func TestCall_Await_Split(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{
			`def echo(args):
    return {"echoed": args.get("text", "")}
`,
		},
	})
	ctx := testCtx(t, 60*time.Second)

	callID, err := v.Call(ctx, "echo", map[string]any{"text": "split"})
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	if callID == "" {
		t.Fatal("Call: empty callID")
	}

	var out struct {
		Echoed string `json:"echoed"`
	}
	if err := v.Await(ctx, callID, &out); err != nil {
		t.Fatalf("Await: %v", err)
	}
	if out.Echoed != "split" {
		t.Errorf("Await result = %q, want %q", out.Echoed, "split")
	}

	// A second Await on the same callID returns ErrUnknown — single-delivery semantics.
	if err := v.Await(ctx, callID, &out); !errors.Is(err, ErrUnknown) {
		t.Errorf("second Await: got %v, want ErrUnknown", err)
	}
}

// TestAwait_CtxExpiryDoesNotConsume verifies that ctx-expiry on Await leaves the in-flight
// call resumable: a subsequent Await on the same callID picks up the result once Python
// finishes.
func TestAwait_CtxExpiryDoesNotConsume(t *testing.T) {
	requirePython3(t)
	v := newVenv(t, Config{
		Sources: []string{
			`import time
def slow(args):
    time.sleep(args.get("seconds", 1))
    return {"done": True}
`,
		},
	})

	startCtx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	if err := v.Start(startCtx); err != nil {
		t.Fatalf("Start: %v", err)
	}

	callCtx, callCancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer callCancel()
	callID, err := v.Call(callCtx, "slow", map[string]any{"seconds": 1})
	if err != nil {
		t.Fatalf("Call: %v", err)
	}

	// First Await with a deadline shorter than the Python sleep — should return ctx error
	// without consuming the entry.
	shortCtx, shortCancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer shortCancel()
	err = v.Await(shortCtx, callID, nil)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("first Await: got %v, want DeadlineExceeded", err)
	}

	// Second Await with a longer deadline — should pick up the result the Python function
	// eventually produces.
	longCtx, longCancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer longCancel()
	var out struct {
		Done bool `json:"done"`
	}
	if err := v.Await(longCtx, callID, &out); err != nil {
		t.Fatalf("second Await: %v", err)
	}
	if !out.Done {
		t.Errorf("second Await result = %+v, want Done=true", out)
	}
}

// TestAwait_MultipleTimeoutsThenSuccess walks the durability pattern: one Call into a Python
// function that sleeps for 2s, three Awaits with an 800ms deadline each. The first two
// timeouts must return DeadlineExceeded without consuming the entry. The third must return
// the eventual result. This is the workflow-task pattern the library was redesigned for:
// the workflow retries the task, each retry re-enters Await on the same persisted callID.
func TestAwait_MultipleTimeoutsThenSuccess(t *testing.T) {
	requirePython3(t)
	v := newVenv(t, Config{
		Sources: []string{
			`import time
def slowval(args):
    time.sleep(2)
    return {"v": 42}
`,
		},
	})

	startCtx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	if err := v.Start(startCtx); err != nil {
		t.Fatalf("Start: %v", err)
	}

	callID, err := v.Call(context.Background(), "slowval", nil)
	if err != nil {
		t.Fatalf("Call: %v", err)
	}

	// First two Awaits: each capped at 800ms, both should time out.
	for i := 1; i <= 2; i++ {
		ctx, cancelAwait := context.WithTimeout(context.Background(), 800*time.Millisecond)
		err = v.Await(ctx, callID, nil)
		cancelAwait()
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("Await #%d: got %v, want DeadlineExceeded", i, err)
		}
	}

	// Third Await: long enough for the Python sleep to be done, even on a slow machine.
	ctx3 := testCtx(t, 20*time.Second)
	var out struct {
		V int `json:"v"`
	}
	if err := v.Await(ctx3, callID, &out); err != nil {
		t.Fatalf("Await #3: %v", err)
	}
	if out.V != 42 {
		t.Errorf("Await #3 result = %d, want 42", out.V)
	}

	// The result was consumed; a fourth Await returns ErrUnknown.
	if err := v.Await(context.Background(), callID, &out); !errors.Is(err, ErrUnknown) {
		t.Errorf("Await #4 (after consume): got %v, want ErrUnknown", err)
	}
}

// TestResult_NonBlocking verifies Result returns (false, nil) for a still-running call and
// (true, nil) with the result populated once the call completes.
func TestResult_NonBlocking(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{
			`import time
def slow(args):
    time.sleep(args.get("seconds", 1))
    return {"done": True}
`,
		},
	})
	ctx := testCtx(t, 60*time.Second)

	callID, err := v.Call(ctx, "slow", map[string]any{"seconds": 1})
	if err != nil {
		t.Fatalf("Call: %v", err)
	}

	// Immediately after Call: not ready yet.
	ready, err := v.Result(ctx, callID, nil)
	if err != nil {
		t.Errorf("Result while pending: err=%v, want nil", err)
	}
	if ready {
		t.Error("Result while pending: ready=true, want false")
	}

	// Wait it out via Await.
	if err := v.Await(ctx, callID, nil); err != nil {
		t.Fatalf("Await: %v", err)
	}

	// After the result was consumed by Await, Result returns ErrUnknown.
	ready, err = v.Result(ctx, callID, nil)
	if ready {
		t.Error("Result after Await consumed: ready=true, want false")
	}
	if !errors.Is(err, ErrUnknown) {
		t.Errorf("Result after Await consumed: got %v, want ErrUnknown", err)
	}
}

// TestResult_AfterCompletion verifies Result returns (true, nil) and populates the result
// when the Python call has already finished.
func TestResult_AfterCompletion(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{
			`def double(args):
    return {"v": args["x"] * 2}
`,
		},
	})
	ctx := testCtx(t, 60*time.Second)

	callID, err := v.Call(ctx, "double", map[string]any{"x": 21})
	if err != nil {
		t.Fatalf("Call: %v", err)
	}

	// Poll Result until ready. The double() call is sub-millisecond on a working host but
	// we still need to let the worker dispatch + the response frame round-trip.
	deadline := time.Now().Add(5 * time.Second)
	var out struct {
		V int `json:"v"`
	}
	for {
		ready, err := v.Result(ctx, callID, &out)
		if err != nil {
			t.Fatalf("Result: %v", err)
		}
		if ready {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("Result never reported ready within 5s")
		}
		time.Sleep(20 * time.Millisecond)
	}
	if out.V != 42 {
		t.Errorf("Result value = %d, want 42", out.V)
	}
}

// TestPoll_StillRunningThenDone walks the deadline-bounded pattern: a Poll whose ctx expires before the Python
// work finishes returns (false, nil) before that deadline and without consuming the entry; a later Poll with time
// to spare delivers the result; and a Poll on an already-expired ctx returns the ctx error.
func TestPoll_StillRunningThenDone(t *testing.T) {
	requirePython3(t)
	v := newVenv(t, Config{
		Sources: []string{
			`import time
def slow(args):
    time.sleep(args.get("seconds", 1))
    return {"done": True}
`,
		},
	})

	startCtx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	if err := v.Start(startCtx); err != nil {
		t.Fatalf("Start: %v", err)
	}

	callID, err := v.Call(context.Background(), "slow", map[string]any{"seconds": 1})
	if err != nil {
		t.Fatalf("Call: %v", err)
	}

	// The window is a fraction of the deadline, so Poll returns before the ctx expires
	shortCtx, shortCancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer shortCancel()
	t0 := time.Now()
	done, err := v.Poll(shortCtx, callID, nil)
	if done || err != nil {
		t.Fatalf("first Poll: got (%v, %v), want (false, nil)", done, err)
	}
	if shortCtx.Err() != nil {
		t.Errorf("first Poll returned after its ctx expired (%v elapsed)", time.Since(t0))
	}

	longCtx, longCancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer longCancel()
	var out struct {
		Done bool `json:"done"`
	}
	done, err = v.Poll(longCtx, callID, &out)
	if !done || err != nil {
		t.Fatalf("second Poll: got (%v, %v), want (true, nil)", done, err)
	}
	if !out.Done {
		t.Errorf("second Poll result = %+v, want Done=true", out)
	}

	// The entry was consumed
	done, err = v.Poll(longCtx, callID, nil)
	if done || !errors.Is(err, ErrUnknown) {
		t.Errorf("third Poll: got (%v, %v), want (false, ErrUnknown)", done, err)
	}

	// An expired ctx returns its error for a call that is still running
	callID, err = v.Call(context.Background(), "slow", map[string]any{"seconds": 1})
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	expiredCtx, expiredCancel := context.WithTimeout(context.Background(), time.Nanosecond)
	defer expiredCancel()
	<-expiredCtx.Done()
	done, err = v.Poll(expiredCtx, callID, nil)
	if done || !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("Poll on expired ctx: got (%v, %v), want (false, DeadlineExceeded)", done, err)
	}
}

// TestLivenessCallback_Ready asserts the callback fires StateReady after a successful Start.
func TestLivenessCallback_Ready(t *testing.T) {
	var (
		mu     sync.Mutex
		states []State
		done   = make(chan struct{}, 4)
	)
	startVenv(t, Config{
		Sources: []string{`def noop(args): return None
`},
		LivenessCallback: func(state State, err error) {
			mu.Lock()
			states = append(states, state)
			mu.Unlock()
			done <- struct{}{}
		},
	})

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for LivenessCallback")
	}
	mu.Lock()
	defer mu.Unlock()
	if len(states) == 0 || states[0] != StateReady {
		t.Errorf("first liveness transition = %v, want StateReady", states)
	}
}

// TestLivenessCallback_Died asserts the callback fires StateDied when the subprocess exits
// unexpectedly (we kill it ourselves to simulate a crash).
func TestLivenessCallback_Died(t *testing.T) {
	var (
		mu    sync.Mutex
		seen  []State
		ready = make(chan struct{}, 1)
		died  = make(chan struct{}, 1)
	)
	v := startVenv(t, Config{
		Sources: []string{`def noop(args): return None
`},
		LivenessCallback: func(state State, err error) {
			mu.Lock()
			seen = append(seen, state)
			mu.Unlock()
			switch state {
			case StateReady:
				select {
				case ready <- struct{}{}:
				default:
				}
			case StateDied:
				select {
				case died <- struct{}{}:
				default:
				}
			}
		},
	})
	select {
	case <-ready:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for StateReady")
	}

	// Kill the worker directly to simulate a crash.
	v.mu.Lock()
	cmd := v.worker.cmd
	v.mu.Unlock()
	if cmd == nil || cmd.Process == nil {
		t.Fatal("no worker process to kill")
	}
	if err := cmd.Process.Kill(); err != nil {
		t.Fatalf("Kill: %v", err)
	}

	select {
	case <-died:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for StateDied")
	}

	// A Call after Died should return ErrDied.
	_, err := v.Call(context.Background(), "noop", nil)
	if !errors.Is(err, ErrDied) {
		t.Errorf("Call after Died: got %v, want ErrDied", err)
	}
}

// TestAwait_AfterDeath asserts that an Await parked on an in-flight call wakes with ErrDied
// when the subprocess crashes.
func TestAwait_AfterDeath(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{
			`import time
def slow(args):
    time.sleep(5)
    return {"done": True}
`,
		},
	})
	ctx := testCtx(t, 60*time.Second)

	callID, err := v.Call(ctx, "slow", nil)
	if err != nil {
		t.Fatalf("Call: %v", err)
	}

	awaitErr := make(chan error, 1)
	go func() {
		awaitErr <- v.Await(context.Background(), callID, nil)
	}()

	// Give Await a moment to park.
	time.Sleep(100 * time.Millisecond)

	v.mu.Lock()
	cmd := v.worker.cmd
	v.mu.Unlock()
	if cmd != nil && cmd.Process != nil {
		_ = cmd.Process.Kill()
	}

	select {
	case err := <-awaitErr:
		if !errors.Is(err, ErrDied) {
			t.Errorf("Await after Died: got %v, want ErrDied", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Await did not wake after subprocess death")
	}
}

// TestStart_Idempotent asserts that two concurrent Start calls converge on the same readiness
// rather than each spawning a worker.
func TestStart_Idempotent(t *testing.T) {
	requirePython3(t)
	v := newVenv(t, Config{
		Sources: []string{`def noop(args): return None
`},
	})

	ctx := testCtx(t, 60*time.Second)

	var wg sync.WaitGroup
	wg.Add(2)
	go func() { defer wg.Done(); _ = v.Start(ctx) }()
	go func() { defer wg.Done(); _ = v.Start(ctx) }()
	wg.Wait()

	if !v.Ready() {
		t.Fatal("Ready() = false after concurrent Start")
	}
}

// TestTail_PreStart_NilSafe asserts that calling Tail* before Start returns nil rather than
// panicking. Lets callers stash a *Venv on a service struct unconditionally and surface
// diagnostics even when Start hasn't run yet.
func TestTail_PreStart_NilSafe(t *testing.T) {
	t.Parallel()
	v, _ := New(Config{})
	defer v.Close(context.Background())
	if out := v.TailStdOut(); out != nil {
		t.Errorf("TailStdOut before Start = %q, want nil", out)
	}
	if out := v.TailStdErr(); out != nil {
		t.Errorf("TailStdErr before Start = %q, want nil", out)
	}
}

// TestSources_Order asserts the caller controls ordering by passing helpers
// before service.py-equivalent definitions.
func TestSources_Order(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{
			`MULTIPLIER = 3
`,
			// Second source refers to the constant from the first.
			`def triple(args):
    return {"value": args["x"] * MULTIPLIER}
`,
		},
	})
	ctx := testCtx(t, 60*time.Second)
	var out struct {
		Value int `json:"value"`
	}
	if err := v.CallAndAwait(ctx, "triple", map[string]any{"x": 7}, &out); err != nil {
		t.Fatalf("CallAndAwait: %v", err)
	}
	if out.Value != 21 {
		t.Errorf("triple(7) = %d, want 21", out.Value)
	}
}

// TestCall_PythonError surfaces the Python exception type and message through Await's error.
func TestCall_PythonError(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{`def boom(args):
    raise ValueError("expected")
`},
	})
	ctx := testCtx(t, 60*time.Second)
	err := v.CallAndAwait(ctx, "boom", nil, nil)
	if err == nil {
		t.Fatal("CallAndAwait: expected error from raising function, got nil")
	}
	if !strings.Contains(err.Error(), "ValueError") || !strings.Contains(err.Error(), "expected") {
		t.Errorf("error = %q, expected to mention ValueError and 'expected'", err)
	}
}

// TestCall_Concurrent dispatches multiple Calls in parallel into a venv with MaxWorkers=4
// and asserts they all complete with correct results. Exercises the calls map and stdin
// write serialization under contention.
func TestCall_Concurrent(t *testing.T) {
	v := startVenv(t, Config{
		MaxWorkers: 4,
		Sources: []string{`def square(args):
    return {"v": args["x"] * args["x"]}
`},
	})
	ctx := testCtx(t, 60*time.Second)

	const N = 16
	var wg sync.WaitGroup
	wg.Add(N)
	errs := make(chan error, N)
	for i := 0; i < N; i++ {
		x := i
		go func() {
			defer wg.Done()
			var out struct {
				V int `json:"v"`
			}
			if err := v.CallAndAwait(ctx, "square", map[string]any{"x": x}, &out); err != nil {
				errs <- err
				return
			}
			if out.V != x*x {
				errs <- errors.New("wrong result")
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Errorf("concurrent Call failed: %v", err)
	}
}

// TestCallAndAwait_NumberFidelity asserts integers beyond float64's 2^53 exact range survive the
// trip from Python, while whole-valued Python floats still decode into Go integer fields.
func TestCallAndAwait_NumberFidelity(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{
			`def numbers(args):
    return {
        "max": 2**63 - 1,
        "min": -2**63,
        "umax": 2**64 - 1,
        "nested": [{"id": 2**53 + 1}],
        "echoed": args["id"],
        "whole": 6 / 2,
        "frac": 0.1,
    }
`,
		},
	})
	ctx := testCtx(t, 60*time.Second)

	type item struct {
		ID int64 `json:"id"`
	}
	type numbers struct {
		Max    int64   `json:"max"`
		Min    int64   `json:"min"`
		Umax   uint64  `json:"umax"`
		Nested []item  `json:"nested"`
		Echoed int64   `json:"echoed"`
		Whole  int     `json:"whole"`
		Frac   float64 `json:"frac"`
	}
	want := numbers{
		Max:    math.MaxInt64,
		Min:    math.MinInt64,
		Umax:   math.MaxUint64,
		Nested: []item{{ID: 1<<53 + 1}},
		Echoed: 1<<53 + 1,
		Whole:  3,
		Frac:   0.1,
	}
	var got numbers
	err := v.CallAndAwait(ctx, "numbers", map[string]any{"id": int64(1<<53 + 1)}, &got)
	if err != nil {
		t.Errorf("CallAndAwait: %v", err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("CallAndAwait result = %+v, want %+v", got, want)
	}
}

// TestCall_NonFiniteResult asserts a result JSON cannot represent (NaN, Infinity) fails the call
// with a Python error rather than leaving the caller waiting, and that the worker stays usable.
func TestCall_NonFiniteResult(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{
			`def parse(args):
    return {"values": [1.0, float(args["s"])]}
`,
		},
	})
	ctx := testCtx(t, 60*time.Second)

	for _, s := range []string{"nan", "inf", "-inf"} {
		callCtx, callCancel := context.WithTimeout(ctx, 5*time.Second)
		err := v.CallAndAwait(callCtx, "parse", map[string]any{"s": s}, nil)
		callCancel()
		if err == nil || !strings.Contains(err.Error(), "ValueError") {
			t.Errorf("CallAndAwait(%s) = %v, want a ValueError", s, err)
		}
	}

	var out struct {
		Values []float64 `json:"values"`
	}
	if err := v.CallAndAwait(ctx, "parse", map[string]any{"s": "2.5"}, &out); err != nil {
		t.Fatalf("CallAndAwait after failures: %v", err)
	}
	if !reflect.DeepEqual(out.Values, []float64{1, 2.5}) {
		t.Errorf("Values = %v, want [1 2.5]", out.Values)
	}
}

// TestCall_PythonOutput asserts anything user code writes to stdout, by whatever route, stays out
// of the frame stream and lands in the stdout ring, separate from stderr.
func TestCall_PythonOutput(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{
			`import os, subprocess, sys
print("from-module")
def noisy(args):
    print("from-print")
    print("from-flush", flush=True)
    print("x" * 20000)
    os.write(1, b"from-fd\n")
    subprocess.run(["echo", "from-subprocess"], check=True)
    print("to-stderr", file=sys.stderr, flush=True)
    return {"ok": True}
`,
		},
	})
	ctx := testCtx(t, 60*time.Second)

	// Two calls: the second shows the frame stream is still in sync after the first one's output.
	for i := range 2 {
		var out struct {
			OK bool `json:"ok"`
		}
		callCtx, callCancel := context.WithTimeout(ctx, 5*time.Second)
		err := v.CallAndAwait(callCtx, "noisy", nil, &out)
		callCancel()
		if err != nil || !out.OK {
			t.Fatalf("CallAndAwait #%d = %+v, %v", i+1, out, err)
		}
	}

	// The rings are filled by separate goroutines, so allow them a moment to catch up.
	want := []string{"from-module", "from-print", "from-flush", "from-fd", "from-subprocess"}
	deadline := time.Now().Add(5 * time.Second)
	for {
		stdout, stderr := string(v.TailStdOut()), string(v.TailStdErr())
		var missing []string
		for _, w := range want {
			if !strings.Contains(stdout, w) {
				missing = append(missing, w)
			}
		}
		if len(missing) == 0 && strings.Contains(stderr, "to-stderr") {
			if strings.Contains(stdout, "to-stderr") || strings.Contains(stderr, "from-") {
				t.Errorf("stdout and stderr are mixed: TailStdErr = %q", stderr)
			}
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("TailStdOut is missing %v; TailStdErr = %q", missing, stderr)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// TestCall_PythonStdin asserts user code that reads stdin sees EOF rather than blocking or
// consuming protocol frames.
func TestCall_PythonStdin(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{
			`import subprocess
def prompt(args):
    return input()
def child(args):
    return subprocess.run(["cat"], stdout=subprocess.PIPE, check=True).stdout.decode()
def echo(args):
    return args
`,
		},
	})
	ctx := testCtx(t, 60*time.Second)
	call := func(fn string, args, result any) error {
		callCtx, callCancel := context.WithTimeout(ctx, 5*time.Second)
		defer callCancel()
		return v.CallAndAwait(callCtx, fn, args, result)
	}

	var out string
	if err := call("child", nil, &out); err != nil || out != "" {
		t.Errorf("child = %q, %v, want empty output", out, err)
	}
	if err := call("prompt", nil, nil); err == nil || !strings.Contains(err.Error(), "EOFError") {
		t.Errorf("prompt = %v, want an EOFError", err)
	}
	if err := call("echo", "hello", &out); err != nil || out != "hello" {
		t.Errorf("echo = %q, %v, want hello", out, err)
	}
}

// TestCall_SystemExit asserts sys.exit in a Python function fails only that call, whether it runs
// before or after the worker has attached its completion callback.
func TestCall_SystemExit(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{
			`import sys, time
def leave(args):
    time.sleep(args["delay"])
    sys.exit(3)
def echo(args):
    return args
`,
		},
	})
	ctx := testCtx(t, 60*time.Second)
	call := func(fn string, args, result any) error {
		callCtx, callCancel := context.WithTimeout(ctx, 5*time.Second)
		defer callCancel()
		return v.CallAndAwait(callCtx, fn, args, result)
	}

	for _, delay := range []float64{0, 0.3} {
		err := call("leave", map[string]any{"delay": delay}, nil)
		if err == nil || !strings.Contains(err.Error(), "SystemExit: 3") {
			t.Errorf("leave(%v) = %v, want SystemExit: 3", delay, err)
		}
		// MaxWorkers is 1, so this also shows the pool thread survived.
		var out string
		if err := call("echo", "hello", &out); err != nil || out != "hello" {
			t.Errorf("echo after leave(%v) = %q, %v, want hello", delay, out, err)
		}
	}
}

// TestStart_SystemExit asserts sys.exit at module level fails Start promptly rather than leaving
// it waiting for ctx to expire.
func TestStart_SystemExit(t *testing.T) {
	requirePython3(t)
	v := newVenv(t, Config{Sources: []string{"import sys\nsys.exit(3)\n"}})

	ctx := testCtx(t, 20*time.Second)
	if err := v.Start(ctx); err == nil || !strings.Contains(err.Error(), "SystemExit: 3") {
		t.Errorf("Start = %v, want SystemExit: 3", err)
	}
}

// TestCall_InvalidResultFailsCall asserts a result with a lone surrogate, which Python's json.dumps
// escapes and JSON refuses, fails the call rather than leaving the caller waiting, and that a caller
// who passes no result is not failed by it.
func TestCall_InvalidResultFailsCall(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{
			`def lone(args):
    return {"s": "\ud800"}
`,
		},
	})
	ctx := testCtx(t, 60*time.Second)

	var out struct {
		S string `json:"s"`
	}
	callCtx, callCancel := context.WithTimeout(ctx, 5*time.Second)
	err := v.CallAndAwait(callCtx, "lone", nil, &out)
	callCancel()
	if err == nil || !strings.Contains(err.Error(), "invalid result") {
		t.Errorf("CallAndAwait = %v, want an invalid result", err)
	}
	if err := v.CallAndAwait(ctx, "lone", nil, nil); err != nil {
		t.Errorf("CallAndAwait without a result = %v, want nil", err)
	}
}

// TestCall_JSONEncoding asserts what the encoding of the arguments and the result gives Python and Go:
// a time.Duration is an integer of nanoseconds both ways, a nil list or map is an empty one, and the
// names of the result match the json tags exactly.
func TestCall_JSONEncoding(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{
			`def describe(args):
    return {
        "timeout": args["timeout"],
        "doubled": args["timeout"] * 2,
        "list": type(args["list"]).__name__ + str(len(args["list"])),
        "map": type(args["map"]).__name__ + str(len(args["map"])),
        "Name": "wrong case",
    }
`,
		},
	})
	ctx := testCtx(t, 60*time.Second)

	type in struct {
		Timeout time.Duration     `json:"timeout"`
		List    []string          `json:"list"`
		Map     map[string]string `json:"map"`
	}
	var out struct {
		Timeout time.Duration `json:"timeout"`
		Doubled time.Duration `json:"doubled"`
		List    string        `json:"list"`
		Map     string        `json:"map"`
		Name    string        `json:"name"`
	}
	err := v.CallAndAwait(ctx, "describe", in{Timeout: 90 * time.Second}, &out)
	if err != nil {
		t.Fatalf("CallAndAwait: %v", err)
	}
	if out.Timeout != 90*time.Second || out.Doubled != 180*time.Second {
		t.Errorf("Timeout = %v, Doubled = %v, want 1m30s and 3m0s", out.Timeout, out.Doubled)
	}
	if out.List != "list0" || out.Map != "dict0" {
		t.Errorf("List = %s, Map = %s, want list0 and dict0", out.List, out.Map)
	}
	if out.Name != "" {
		t.Errorf("Name = %q, want it unmatched by the name Name", out.Name)
	}
}

// TestCall_DuplicateNames asserts that when two keys of a dict have the same JSON name, the last one
// wins and is not merged with the first.
func TestCall_DuplicateNames(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{
			`def dup(args):
    return {1: {"a": 1}, "1": {"b": 2}}
`,
		},
	})
	ctx := testCtx(t, 60*time.Second)

	var out map[string]map[string]int
	if err := v.CallAndAwait(ctx, "dup", nil, &out); err != nil {
		t.Fatalf("CallAndAwait: %v", err)
	}
	want := map[string]map[string]int{"1": {"b": 2}}
	if !reflect.DeepEqual(out, want) {
		t.Errorf("result = %v, want %v", out, want)
	}
}

// TestCall_DeepResultFailsCall asserts a result nested too deeply to decode fails the call rather than
// leaving the caller waiting. Python itself refuses to encode it in some versions.
func TestCall_DeepResultFailsCall(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{
			`def deep(args):
    r = []
    for _ in range(20000):
        r = [r]
    return r
`,
		},
	})
	ctx := testCtx(t, 60*time.Second)

	var out any
	callCtx, callCancel := context.WithTimeout(ctx, 10*time.Second)
	defer callCancel()
	err := v.CallAndAwait(callCtx, "deep", nil, &out)
	if err == nil || errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("CallAndAwait = %v, want the call to fail", err)
	}
}

// TestTailStdErr_Traceback asserts the traceback of a failed call is in the stderr buffer by the time the
// call returns, and is not in the error.
func TestTailStdErr_Traceback(t *testing.T) {
	v := startVenv(t, Config{
		Sources: []string{
			`def inner():
    raise ValueError("expected")

def outer(args):
    inner()
`,
		},
	})
	ctx := testCtx(t, 60*time.Second)

	err := v.CallAndAwait(ctx, "outer", nil, nil)
	if err == nil || strings.Contains(err.Error(), "Traceback") {
		t.Errorf("CallAndAwait = %v, want an error without the traceback", err)
	}
	tail := string(v.TailStdErr())
	for _, want := range []string{"Traceback (most recent call last)", "in inner", "ValueError: expected"} {
		if !strings.Contains(tail, want) {
			t.Errorf("TailStdErr = %q, want it to contain %q", tail, want)
		}
	}
}

// TestCompleteCall_AfterClose asserts a result that arrives after Close has failed its call is ignored,
// rather than closing the call's channel a second time, which panics.
func TestCompleteCall_AfterClose(t *testing.T) {
	v, err := New(Config{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	entry := &callEntry{funcName: "f", done: make(chan struct{})}
	v.calls["a"] = entry
	if err := v.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}

	v.dispatch(nil, &inboundFrame{Type: frameCallDone, CallID: "a", OK: true})

	if err := v.Await(context.Background(), "a", nil); !errors.Is(err, ErrClosed) {
		t.Errorf("Await = %v, want ErrClosed", err)
	}
}

// TestCompleteCall_RacesClose asserts a result that arrives while Close is failing its call neither
// panics nor races with it.
func TestCompleteCall_RacesClose(t *testing.T) {
	for range 200 {
		v, err := New(Config{})
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		v.calls["a"] = &callEntry{funcName: "f", done: make(chan struct{})}
		var wg sync.WaitGroup
		wg.Go(func() {
			v.dispatch(nil, &inboundFrame{Type: frameCallDone, CallID: "a", OK: true})
		})
		_ = v.Close(context.Background())
		wg.Wait()
		if err := v.Await(context.Background(), "a", nil); err != nil && !errors.Is(err, ErrClosed) {
			t.Fatalf("Await = %v, want nil or ErrClosed", err)
		}
	}
}

// TestStart_WorkerExits asserts Start returns when the worker exits while loading the sources, rather than
// waiting for ctx to end.
func TestStart_WorkerExits(t *testing.T) {
	requirePython3(t)
	v := newVenv(t, Config{Sources: []string{"import os\nos._exit(3)\n"}})
	ctx := testCtx(t, 60*time.Second)
	err := v.Start(ctx)
	if !errors.Is(err, ErrDied) || !strings.Contains(err.Error(), "exit status 3") {
		t.Errorf("Start = %v, want ErrDied with exit status 3", err)
	}
}

// TestStart_AfterDeath asserts a Venv whose worker died can be started again and called.
func TestStart_AfterDeath(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{`import os
def die(args): os._exit(1)
def ok(args): return 7
`}})
	ctx := testCtx(t, 60*time.Second)
	for range 2 {
		if err := v.CallAndAwait(ctx, "die", nil, nil); !errors.Is(err, ErrDied) {
			t.Fatalf("die = %v, want ErrDied", err)
		}
		if err := v.Start(ctx); err != nil {
			t.Fatalf("Start after death: %v", err)
		}
		var out int
		if err := v.CallAndAwait(ctx, "ok", nil, &out); err != nil || out != 7 {
			t.Fatalf("ok = %d, %v, want 7", out, err)
		}
	}
}

// TestStart_InterruptedBootstrap asserts a Start whose ctx ends while the venv is being created, after its
// python binary is in place but before pip is, does not break the next Start.
func TestStart_InterruptedBootstrap(t *testing.T) {
	requirePython3(t)
	interp := filepath.Join(t.TempDir(), "python-slow")
	script := `#!/bin/sh
for dir; do :; done
mkdir -p "$dir/bin"
ln -s "$(command -v python3)" "$dir/bin/python"
exec sleep 30
`
	if err := os.WriteFile(interp, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	v := newVenv(t, Config{PythonInterpreter: interp})
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	err := v.Start(ctx)
	cancel()
	if err == nil || !venvBinaryExists(v.venvDir()) {
		t.Fatalf("Start = %v, want it interrupted once the python binary exists", err)
	}

	v.cfg.PythonInterpreter = "python3"
	ctx, cancel = context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	if err := v.Start(ctx); err != nil {
		t.Fatalf("Start after an interrupted one: %v", err)
	}
	if _, err := os.Stat(filepath.Join(v.venvDir(), "bin", "pip")); err != nil {
		t.Errorf("pip after the second Start: %v", err)
	}
}

// probeWheel makes a wheel of a package named pyvenvprobe, so that pip has something to install offline. Its VALUE is 1.
func probeWheel(t *testing.T) string {
	t.Helper()
	t.Setenv("PIP_NO_INDEX", "1")
	t.Setenv("PIP_DISABLE_PIP_VERSION_CHECK", "1")
	path := filepath.Join(t.TempDir(), "pyvenvprobe-1.0-py3-none-any.whl")
	const info = "pyvenvprobe-1.0.dist-info/"
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	zw := zip.NewWriter(f)
	for _, file := range [][2]string{
		{"pyvenvprobe.py", "VALUE = 1\n"},
		{info + "METADATA", "Metadata-Version: 2.1\nName: pyvenvprobe\nVersion: 1.0\n"},
		{info + "WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"},
		{info + "RECORD", "pyvenvprobe.py,,\n" + info + "METADATA,,\n" + info + "WHEEL,,\n" + info + "RECORD,,\n"},
	} {
		w, err := zw.Create(file[0])
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(file[1])); err != nil {
			t.Fatal(err)
		}
	}
	if err := errors.Join(zw.Close(), f.Close()); err != nil {
		t.Fatal(err)
	}
	return path
}

// TestCall_SmallOutputBuffer asserts output larger than the buffer neither fails nor blocks Python.
func TestCall_SmallOutputBuffer(t *testing.T) {
	v := startVenv(t, Config{OutputBufferKB: 1, Sources: []string{`import sys
def flood(args):
    for f in (sys.stdout, sys.stderr):
        f.write("x" * 400000 + "\\n")
        f.flush()
    return 1
`}})
	ctx := testCtx(t, 10*time.Second)
	for range 2 {
		if err := v.CallAndAwait(ctx, "flood", nil, nil); err != nil {
			t.Fatalf("flood: %v", err)
		}
	}
}

// TestCall_RacesClose asserts calls made while the Venv closes either complete or return ErrClosed.
func TestCall_RacesClose(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{"def one(args): return 1\n"}})
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			for {
				err := v.CallAndAwait(ctx, "one", nil, nil)
				if err == nil {
					continue
				}
				if !errors.Is(err, ErrClosed) {
					t.Errorf("CallAndAwait = %v, want ErrClosed", err)
				}
				return
			}
		})
	}
	time.Sleep(20 * time.Millisecond)
	_ = v.Close(context.Background())
	wg.Wait()
}

// slowSource takes a minute to load. It leaves a file by which loadingSources tells that it began.
const slowSource = `import sys, time
open(sys.argv[0] + ".loading", "w").close()
time.sleep(60)
`

func loadingSources(v *Venv) bool {
	v.mu.Lock() // Start sets the directory
	defer v.mu.Unlock()
	_, err := os.Stat(v.metaPath("worker.py.loading"))
	return err == nil
}

// TestClose_DuringStart asserts Close interrupts a Start in progress, at any stage of it, and leaves
// nothing behind.
func TestClose_DuringStart(t *testing.T) {
	requirePython3(t)
	closeWhen := func(t *testing.T, reached func(v *Venv) bool) {
		t.Helper()
		v, err := New(Config{Sources: []string{slowSource}})
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		started := make(chan error, 1)
		go func() { started <- v.Start(context.Background()) }()
		deadline := time.Now().Add(20 * time.Second)
		for !reached(v) && time.Now().Before(deadline) {
			time.Sleep(5 * time.Millisecond)
		}
		if err := v.Close(context.Background()); err != nil {
			t.Errorf("Close: %v", err)
		}
		if _, err := os.Stat(v.dir); !os.IsNotExist(err) {
			t.Errorf("directory after Close: %v, want it removed", err)
		}
		select {
		case err := <-started:
			if !errors.Is(err, ErrClosed) {
				t.Errorf("Start = %v, want ErrClosed", err)
			}
		case <-time.After(5 * time.Second):
			t.Error("Start did not return after Close")
		}
	}
	t.Run("CreatingVenv", func(t *testing.T) {
		closeWhen(t, func(v *Venv) bool {
			v.mu.Lock()
			defer v.mu.Unlock()
			return v.dir != "" && venvBinaryExists(v.venvDir())
		})
	})
	t.Run("LoadingSources", func(t *testing.T) {
		closeWhen(t, loadingSources)
	})
}

// TestWorker_ExitsOnEOF asserts the worker exits when its frames end, as happens when the Go program
// dies, even with a call still running.
func TestWorker_ExitsOnEOF(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{"import time\ndef nap(args): time.sleep(60)\n"}})
	ctx := testCtx(t, 10*time.Second)
	callID, err := v.Call(ctx, "nap", nil)
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	time.Sleep(200 * time.Millisecond) // let the call begin
	_ = v.worker.frames.Close()
	if err := v.Await(ctx, callID, nil); !errors.Is(err, ErrDied) {
		t.Errorf("Await = %v, want ErrDied", err)
	}
}

// TestCall_UnprintableError asserts an exception whose __str__ raises still fails its call.
func TestCall_UnprintableError(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{`class Mute(Exception):
    def __str__(self):
        raise RuntimeError("no")
def boom(args): raise Mute()
`}})
	ctx := testCtx(t, 10*time.Second)
	err := v.CallAndAwait(ctx, "boom", nil, nil)
	if err == nil || !strings.Contains(err.Error(), "Mute") {
		t.Errorf("boom = %v, want it to fail with Mute", err)
	}
}

// TestNew_DefaultLogger asserts a nil Logger logs to the standard logger.
func TestNew_DefaultLogger(t *testing.T) {
	var buf bytes.Buffer
	defer log.SetOutput(log.Writer())
	log.SetOutput(&buf)
	v := newVenv(t, Config{})
	v.dispatch(nil, &inboundFrame{Type: frameError, ErrorType: "ProtocolError", ErrorMessage: "bad frame"})
	want := `ERROR pyvenv: worker reported error errorType="ProtocolError" errorMessage="bad frame"`
	if !strings.Contains(buf.String(), want) {
		t.Errorf("log = %q, want it to contain %q", buf.String(), want)
	}
}

// slowLogger blocks for a while on each error, and with it the goroutine that reads the worker's frames.
type slowLogger struct{ delay time.Duration }

func (slowLogger) LogInfo(ctx context.Context, msg string, kv ...any)    {}
func (l slowLogger) LogError(ctx context.Context, msg string, kv ...any) { time.Sleep(l.delay) }

// TestAwait_ResultBeforeDeath asserts a result that the worker wrote before it died is delivered, even if
// it was still in the pipe when the worker exited.
func TestAwait_ResultBeforeDeath(t *testing.T) {
	v := startVenv(t, Config{Logger: slowLogger{delay: time.Second}, Sources: []string{`import os, sys, threading
def last(args):
    threading.Timer(0.2, lambda: (sys.stderr.write("last words"), sys.stderr.flush(), os._exit(1))).start()
    return 7
`}})
	// The worker answers an unknown frame with an error frame, which keeps the reader busy in the logger
	frame, err := encodeFrame(map[string]any{"type": "bogus"})
	if err != nil {
		t.Fatal(err)
	}
	if err := v.worker.out.push(frame); err != nil {
		t.Fatal(err)
	}
	ctx := testCtx(t, 10*time.Second)
	var out int
	if err := v.CallAndAwait(ctx, "last", nil, &out); err != nil || out != 7 {
		t.Errorf("last = %d, %v, want 7", out, err)
	}
	for v.Ready() && ctx.Err() == nil {
		time.Sleep(5 * time.Millisecond)
	}
	if tail := string(v.TailStdErr()); !strings.Contains(tail, "last words") {
		t.Errorf("TailStdErr after death = %q, want it to contain the last words", tail)
	}
}

// TestCall_WholeFloats asserts a whole Python float that a Go integer can hold arrives with its exact value.
func TestCall_WholeFloats(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{"def floats(args): return [float(2**60), float(-2**63), float(2**53), 6 / 2]\n"}})
	ctx := testCtx(t, 10*time.Second)
	var out []int64
	if err := v.CallAndAwait(ctx, "floats", nil, &out); err != nil {
		t.Fatalf("floats: %v", err)
	}
	if want := []int64{1 << 60, -1 << 63, 1 << 53, 3}; !reflect.DeepEqual(out, want) {
		t.Errorf("floats = %v, want %v", out, want)
	}
}

// TestStart_KeepsResults asserts a restart after a death keeps the results that were not yet claimed, and
// that the calls the death interrupted still report it.
func TestStart_KeepsResults(t *testing.T) {
	v := startVenv(t, Config{MaxWorkers: 2, Sources: []string{`import os, time
def ok(args): return 7
def nap(args): time.sleep(60)
def die(args): os._exit(1)
`}})
	ctx := testCtx(t, 30*time.Second)
	finished, err := v.Call(ctx, "ok", nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := v.CallAndAwait(ctx, "ok", nil, nil); err != nil {
		t.Fatal(err)
	}
	interrupted, err := v.Call(ctx, "nap", nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := v.CallAndAwait(ctx, "die", nil, nil); !errors.Is(err, ErrDied) {
		t.Fatalf("die = %v, want ErrDied", err)
	}
	if err := v.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	var out int
	if err := v.Await(ctx, finished, &out); err != nil || out != 7 {
		t.Errorf("result from before the death = %d, %v, want 7", out, err)
	}
	if err := v.Await(ctx, interrupted, nil); !errors.Is(err, ErrDied) {
		t.Errorf("interrupted call = %v, want ErrDied", err)
	}
}

// TestCallAndAwait_TimeoutForgetsCall asserts a call that CallAndAwait gave up on, whose callID nobody has,
// leaves no result behind.
func TestCallAndAwait_TimeoutForgetsCall(t *testing.T) {
	v := startVenv(t, Config{ResultCacheTTL: -1, Sources: []string{"import time\ndef nap(args): time.sleep(args)\n"}})
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	err := v.CallAndAwait(ctx, "nap", 0.5, nil)
	cancel()
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("nap = %v, want DeadlineExceeded", err)
	}
	// With one worker thread, this one completes after the first
	ctx, cancel = context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := v.CallAndAwait(ctx, "nap", 0, nil); err != nil {
		t.Fatal(err)
	}
	v.pendingMu.Lock()
	defer v.pendingMu.Unlock()
	if len(v.calls) != 0 {
		t.Errorf("%d calls left behind, want none", len(v.calls))
	}
}

// TestSources_Separate asserts each source is compiled as a file of its own, in one importable module.
func TestSources_Separate(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{
		"from __future__ import annotations\nimport pickle\nclass Point:\n    x: Undefined = 7\n",
		`"""A docstring may come first."""
from __future__ import annotations
def roundtrip(args):
    return [pickle.loads(pickle.dumps(Point())).x, __name__]
def boom(args):
    raise ValueError("expected")  # the raising line
`,
	}})
	ctx := testCtx(t, 10*time.Second)
	var out []any
	if err := v.CallAndAwait(ctx, "roundtrip", nil, &out); err != nil {
		t.Fatalf("roundtrip: %v", err)
	}
	if want := []any{7.0, "pyvenv_sources"}; !reflect.DeepEqual(out, want) {
		t.Errorf("roundtrip = %v, want %v", out, want)
	}
	if err := v.CallAndAwait(ctx, "boom", nil, nil); err == nil {
		t.Error("boom succeeded, want an error")
	}
	tail := string(v.TailStdErr())
	for _, want := range []string{`"<Sources[1]>", line 6`, "# the raising line"} {
		if !strings.Contains(tail, want) {
			t.Errorf("TailStdErr = %q, want it to contain %q", tail, want)
		}
	}
}

// TestLivenessCallback_Order asserts transitions are delivered one at a time in the order they happened.
func TestLivenessCallback_Order(t *testing.T) {
	const transitions = 1000
	var seen []int // not guarded: the race detector would tell if deliveries overlap
	done := make(chan struct{})
	v := newVenv(t, Config{LivenessCallback: func(state State, err error) {
		seen = append(seen, int(state))
		if len(seen) == transitions {
			close(done)
		}
	}})
	for i := range transitions {
		v.fireLiveness(State(i), nil)
	}
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("not all transitions were delivered")
	}
	for i, state := range seen {
		if state != i {
			t.Fatalf("transition %d was delivered as number %d", state, i)
		}
	}
}

// TestLivenessCallback_Restart asserts the callback can restart a worker that died, as the README suggests.
func TestLivenessCallback_Restart(t *testing.T) {
	requirePython3(t)
	states := make(chan State, 10)
	var v *Venv
	v, err := New(Config{
		Sources: []string{"import os\ndef die(args): os._exit(1)\n"},
		LivenessCallback: func(state State, err error) {
			states <- state
			if state == StateDied {
				if err := v.Start(context.Background()); err != nil {
					t.Errorf("Start in the callback: %v", err)
				}
			}
		},
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer v.Close(context.Background())
	ctx := testCtx(t, 60*time.Second)
	if err := v.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if err := v.CallAndAwait(ctx, "die", nil, nil); !errors.Is(err, ErrDied) {
		t.Fatalf("die = %v, want ErrDied", err)
	}
	for i, want := range []State{StateReady, StateDied, StateReady} {
		select {
		case got := <-states:
			if got != want {
				t.Fatalf("transition %d = %v, want %v", i, got, want)
			}
		case <-ctx.Done():
			t.Fatalf("transition %d was not delivered", i)
		}
	}
}

// TestWaitLoop_PriorWorker asserts the late end of the waitLoop of a prior worker, which a failed Start left
// behind, leaves the worker that replaced it alone.
func TestWaitLoop_PriorWorker(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{"def ok(args): return 7\n"}})
	prior := exec.Command("true")
	if err := prior.Start(); err != nil {
		t.Fatal(err)
	}
	v.waitLoop(&worker{cmd: prior, out: newFrameQueue(), exited: make(chan struct{})}, func() {})
	if !v.Ready() {
		t.Error("Ready = false after a prior worker exited")
	}
	ctx := testCtx(t, 10*time.Second)
	if err := v.CallAndAwait(ctx, "ok", nil, nil); err != nil {
		t.Errorf("ok = %v, want nil", err)
	}
}

// TestStart_RequirementsNotLogged asserts the log doesn't have the requirements, whose URLs can hold credentials.
func TestStart_RequirementsNotLogged(t *testing.T) {
	requirePython3(t)
	t.Setenv("PIP_NO_INDEX", "1")
	t.Setenv("PIP_DISABLE_PIP_VERSION_CHECK", "1")
	var buf bytes.Buffer
	defer log.SetOutput(log.Writer())
	log.SetOutput(&buf)
	v := newVenv(t, Config{Requirements: []string{"--index-url=https://user:hunter2@localhost/simple", "no-such-package-of-pyvenv"}})
	ctx := testCtx(t, 60*time.Second)
	err := v.Start(ctx)
	if err == nil || strings.Contains(err.Error(), "hunter2") {
		t.Errorf("Start = %v, want a failure that doesn't have the credentials", err)
	}
	if out := buf.String(); !strings.Contains(out, "pip install") || strings.Contains(out, "hunter2") {
		t.Errorf("log = %q, want it to mention pip install without the credentials", out)
	}
}

// TestCall_UnformattableError asserts an exception that the traceback module can't format fails its call, and
// leaves the worker able to serve the next.
func TestCall_UnformattableError(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{`class Nasty(Exception):
    @property
    def __cause__(self):
        raise RuntimeError("no")
def boom(args): raise Nasty("the message")
def ok(args): return 7
`}})
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	err := v.CallAndAwait(ctx, "boom", nil, nil)
	if err == nil || !strings.Contains(err.Error(), "Nasty: the message") {
		t.Errorf("boom = %v, want it to fail with Nasty", err)
	}
	ctx, cancel = context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := v.CallAndAwait(ctx, "ok", nil, nil); err != nil {
		t.Errorf("ok after boom: %v", err)
	}
}

// TestStart_WaitHonorsCtx asserts a Start that waits for another one to finish returns when its own ctx ends.
func TestStart_WaitHonorsCtx(t *testing.T) {
	requirePython3(t)
	v := newVenv(t, Config{Sources: []string{"import time\ntime.sleep(30)\n"}})
	firstCtx, cancelFirst := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancelFirst()
	first := make(chan error, 1)
	go func() { first <- v.Start(firstCtx) }()
	time.Sleep(200 * time.Millisecond) // let the first one begin

	ctx := testCtx(t, 75*time.Millisecond)
	began := time.Now()
	if err := v.Start(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("second Start = %v, want DeadlineExceeded", err)
	}
	if took := time.Since(began); took > 2*time.Second {
		t.Errorf("second Start took %v with a ctx of 75ms", took)
	}
	cancelFirst()
	<-first
}

// TestWorker_ExitsOnEOFWhileLoading asserts the worker exits when its frames end while the sources are loading.
func TestWorker_ExitsOnEOFWhileLoading(t *testing.T) {
	requirePython3(t)
	v := newVenv(t, Config{Sources: []string{slowSource}})
	ctx := testCtx(t, 15*time.Second)
	started := make(chan error, 1)
	go func() { started <- v.Start(ctx) }()
	for !loadingSources(v) && ctx.Err() == nil {
		time.Sleep(5 * time.Millisecond)
	}
	v.mu.Lock()
	frames := v.worker.frames
	v.mu.Unlock()
	_ = frames.Close()
	if err := <-started; !errors.Is(err, ErrDied) {
		t.Errorf("Start = %v, want ErrDied", err)
	}
}

// TestSources_MainThread asserts the sources load on Python's main thread, which some libraries require.
func TestSources_MainThread(t *testing.T) {
	startVenv(t, Config{Sources: []string{"import threading\nassert threading.current_thread() is threading.main_thread()\n"}})
}

// TestClose_DropsResults asserts Close lets go of the results that were not claimed, and that claiming one
// afterward returns ErrClosed.
func TestClose_DropsResults(t *testing.T) {
	v, err := New(Config{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	v.calls["a"] = &callEntry{funcName: "f", done: make(chan struct{})}
	v.dispatch(nil, &inboundFrame{Type: frameCallDone, CallID: "a", OK: true})
	_ = v.Close(context.Background())
	if len(v.calls) != 0 {
		t.Errorf("%d calls left after Close, want none", len(v.calls))
	}
	ctx := context.Background()
	if err := v.Await(ctx, "a", nil); !errors.Is(err, ErrClosed) {
		t.Errorf("Await = %v, want ErrClosed", err)
	}
	if _, err := v.Result(ctx, "a", nil); !errors.Is(err, ErrClosed) {
		t.Errorf("Result = %v, want ErrClosed", err)
	}
	if _, err := v.Poll(ctx, "a", nil); !errors.Is(err, ErrClosed) {
		t.Errorf("Poll = %v, want ErrClosed", err)
	}
}

// TestCall_UndecodableArgs asserts args that Go encodes but Python refuses to decode fail only their own call.
func TestCall_UndecodableArgs(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{"def ok(args): return 7\n"}})
	ctx := testCtx(t, 20*time.Second)
	var nested any
	for range 9000 {
		nested = []any{nested}
	}
	for _, tc := range []struct {
		name, errType string
		args          any
	}{
		{"long integer", "ValueError", new(big.Int).Exp(big.NewInt(10), big.NewInt(4500), nil)},
		{"deep nesting", "RecursionError", nested},
	} {
		// Whether Python refuses them depends on its version
		err := v.CallAndAwait(ctx, "ok", tc.args, nil)
		if err != nil && !strings.Contains(err.Error(), tc.errType) {
			t.Errorf("%s: %v, want nil or a %s", tc.name, err, tc.errType)
		}
		if err := v.CallAndAwait(ctx, "ok", nil, nil); err != nil {
			t.Fatalf("call after %s: %v", tc.name, err)
		}
	}
}

// TestClose_Concurrent asserts a second Close returns only once the first one is done, or its own ctx ends.
func TestClose_Concurrent(t *testing.T) {
	v, err := New(Config{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	v.startLock <- struct{}{} // as a Start in progress does, which holds up the first Close
	first := make(chan error, 1)
	go func() { first <- v.Close(context.Background()) }()
	for !v.closed.Load() {
		time.Sleep(time.Millisecond)
	}
	ctx := testCtx(t, 50*time.Millisecond)
	if err := v.Close(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("second Close = %v while the first is in progress, want DeadlineExceeded", err)
	}
	second := make(chan error, 1)
	go func() { second <- v.Close(context.Background()) }()
	<-v.startLock
	if err := errors.Join(<-first, <-second); err != nil {
		t.Errorf("Close: %v", err)
	}
	for range 50 {
		if err := v.Close(ctx); err != nil { // its ctx has ended by now
			t.Fatalf("Close of a closed Venv = %v, want nil", err)
		}
	}
}

// TestStart_AfterClose asserts Start on a closed Venv returns ErrClosed, whatever the state of its ctx.
func TestStart_AfterClose(t *testing.T) {
	v, err := New(Config{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	_ = v.Close(context.Background())
	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	for range 50 {
		for _, ctx := range []context.Context{context.Background(), canceled} {
			if err := v.Start(ctx); !errors.Is(err, ErrClosed) {
				t.Fatalf("Start = %v, want ErrClosed", err)
			}
		}
	}
}

// TestNew_OutputBufferTooLarge asserts New refuses an OutputBufferKB whose size in bytes overflows an int.
func TestNew_OutputBufferTooLarge(t *testing.T) {
	newVenv(t, Config{OutputBufferKB: math.MaxInt / 1024})
	for _, kb := range []int{math.MaxInt/1024 + 1, math.MaxInt} {
		v, err := New(Config{OutputBufferKB: kb})
		if err == nil {
			_ = v.Close(context.Background())
			t.Errorf("New with OutputBufferKB %d succeeded, want an error", kb)
		}
	}
}

// TestCall_MultiprocessingSpawn asserts a process that multiprocessing spawns, which imports worker.py again,
// can print.
func TestCall_MultiprocessingSpawn(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{`import multiprocessing
def spawn(args):
    p = multiprocessing.get_context("spawn").Process(target=print, args=("hello from the child",))
    p.start()
    p.join()
    return p.exitcode
`}})
	var exitCode int
	if err := v.CallAndAwait(testCtx(t, 20*time.Second), "spawn", nil, &exitCode); err != nil || exitCode != 0 {
		t.Errorf("spawn = %d, %v, want 0; stderr: %s", exitCode, err, v.TailStdErr())
	}
	deadline := time.Now().Add(5 * time.Second)
	for !strings.Contains(string(v.TailStdOut()), "hello from the child") {
		if time.Now().After(deadline) {
			t.Fatalf("TailStdOut = %q, want the child's output", v.TailStdOut())
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// TestStart_CancelWithSubprocess asserts a canceled Start returns promptly even if a subprocess of the sources
// holds on to the output pipes.
func TestStart_CancelWithSubprocess(t *testing.T) {
	requirePython3(t)
	v := newVenv(t, Config{Sources: []string{"import subprocess\nsubprocess.Popen(['sleep', '5'])\n", slowSource}})
	ctx, cancel := context.WithCancel(testCtx(t, 30*time.Second))
	defer cancel()
	started := make(chan error, 1)
	go func() { started <- v.Start(ctx) }()
	for !loadingSources(v) && ctx.Err() == nil {
		time.Sleep(5 * time.Millisecond)
	}
	cancel()
	began := time.Now()
	if err := <-started; !errors.Is(err, context.Canceled) {
		t.Errorf("Start = %v, want Canceled", err)
	}
	if took := time.Since(began); took > time.Second {
		t.Errorf("Start returned %v after it was canceled", took)
	}
}

// closingLogger closes the Venv on the first message.
type closingLogger struct{ v *Venv }

func (l *closingLogger) LogInfo(ctx context.Context, msg string, kv ...any) {
	_ = l.v.Close(context.Background())
}
func (l *closingLogger) LogError(ctx context.Context, msg string, kv ...any) {}

// TestClose_FromLogger asserts a Logger can close the Venv from within Start.
func TestClose_FromLogger(t *testing.T) {
	logger := &closingLogger{}
	v, err := New(Config{Logger: logger})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	logger.v = v
	started := make(chan error, 1)
	go func() { started <- v.Start(context.Background()) }()
	select {
	case err := <-started:
		if !errors.Is(err, ErrClosed) {
			t.Errorf("Start = %v, want ErrClosed", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Start and Close wait for each other")
	}
	if err := v.Close(testCtx(t, 10*time.Second)); err != nil {
		t.Errorf("Close: %v", err)
	}
}

// TestCall_PatchedJSON asserts Python code that replaces json.dumps doesn't affect the frames, and that a response
// that can't be written at all ends the worker rather than leave the caller waiting.
func TestCall_PatchedJSON(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{`import json
json.dumps = lambda *args, **kwargs: b"{}"
def ok(args): return 7
def sabotage(args):
    def encode(self, obj): raise RuntimeError("no")
    json.JSONEncoder.encode = encode
`}})
	ctx := testCtx(t, 10*time.Second)
	var out int
	if err := v.CallAndAwait(ctx, "ok", nil, &out); err != nil || out != 7 {
		t.Fatalf("ok = %d, %v, want 7", out, err)
	}
	if err := v.CallAndAwait(ctx, "sabotage", nil, nil); !errors.Is(err, ErrDied) {
		t.Errorf("sabotage = %v, want ErrDied", err)
	}
}

// TestStart_VanishedDir asserts Start recovers when the directory was deleted, such as by a cleaner of temp files.
func TestStart_VanishedDir(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{"import os\ndef die(args): os._exit(1)\ndef hello(args): print('hello')\n"}})
	ctx := testCtx(t, 30*time.Second)
	if err := os.RemoveAll(v.dir); err != nil {
		t.Fatal(err)
	}
	if err := v.CallAndAwait(ctx, "die", nil, nil); !errors.Is(err, ErrDied) {
		t.Fatalf("die = %v, want ErrDied", err)
	}
	if err := v.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if info, err := os.Stat(v.dir); err != nil || info.Mode().Perm() != 0o700 {
		t.Errorf("directory = %v, %v, want it private", info, err)
	}
	if err := v.CallAndAwait(ctx, "hello", nil, nil); err != nil {
		t.Fatalf("hello: %v", err)
	}
	for !strings.Contains(string(v.TailStdOut()), "hello") {
		if ctx.Err() != nil {
			t.Fatal("TailStdOut doesn't have the output of the new worker")
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// TestCall_NonJSONResult asserts the few types with an evident text form arrive as text, and that any other that
// JSON doesn't have fails the call.
func TestCall_NonJSONResult(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{`import datetime, decimal, pathlib, uuid
def text(args):
    return [datetime.date(2026, 1, 2), decimal.Decimal("1.50"), pathlib.Path("/a/b"), uuid.UUID(int=0)]
async def coroutine(args): return 1
def generator(args): yield 1
def set_(args): return {1, 2}
def bytes_(args): return {"nested": b"ab"}
def object_(args): return object()
`}})
	ctx := testCtx(t, 10*time.Second)
	var out []string
	if err := v.CallAndAwait(ctx, "text", nil, &out); err != nil {
		t.Fatalf("text: %v", err)
	}
	if want := []string{"2026-01-02", "1.50", "/a/b", "00000000-0000-0000-0000-000000000000"}; !reflect.DeepEqual(out, want) {
		t.Errorf("text = %q, want %q", out, want)
	}
	for _, fn := range []string{"coroutine", "generator", "set_", "bytes_", "object_"} {
		if err := v.CallAndAwait(ctx, fn, nil, nil); err == nil || !strings.Contains(err.Error(), "TypeError") {
			t.Errorf("%s = %v, want a TypeError", fn, err)
		}
	}
}

// TestCall_Fork asserts a child that Python code forks can't respond to the call of its parent.
func TestCall_Fork(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{`import os, sys
def fork(args):
    pid = os.fork()
    if pid == 0:
        if args == "return": return "child"
        if args == "raise": raise ValueError("child")
        sys.exit(3)
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
`}})
	ctx := testCtx(t, 10*time.Second)
	for how, want := range map[string]int{"return": 0, "raise": 1, "exit": 3} {
		var status int
		if err := v.CallAndAwait(ctx, "fork", how, &status); err != nil || status != want {
			t.Errorf("fork and %s = %d, %v, want %d", how, status, err, want)
		}
	}
}

// TestCall_SignalSubprocess asserts a subprocess of Python code can be stopped with SIGINT and SIGTERM, although the
// worker itself doesn't heed them.
func TestCall_SignalSubprocess(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{`import subprocess
def stop(signum):
    p = subprocess.Popen(["sleep", "3"])
    p.send_signal(signum)
    return p.wait()
`}})
	for signum, want := range map[int]int{2: -2, 15: -15} {
		var status int
		if err := v.CallAndAwait(testCtx(t, 10*time.Second), "stop", signum, &status); err != nil || status != want {
			t.Errorf("signal %d = %d, %v, want %d", signum, status, err, want)
		}
	}
}

// TestResultCacheTTL asserts a result that nobody claims expires, and that a call still running doesn't.
func TestResultCacheTTL(t *testing.T) {
	v := newVenv(t, Config{})
	v.pendingMu.Lock()
	for _, id := range []string{"finished", "running"} {
		v.calls[id] = &callEntry{done: make(chan struct{})}
	}
	v.pendingMu.Unlock()
	v.dispatch(nil, &inboundFrame{Type: frameCallDone, CallID: "finished", OK: true})
	go v.cleanupLoop(10 * time.Millisecond)
	ctx := testCtx(t, 10*time.Second)
	for {
		if _, err := v.lookup("finished"); errors.Is(err, ErrUnknown) {
			break
		}
		if ctx.Err() != nil {
			t.Fatal("the result did not expire")
		}
		time.Sleep(10 * time.Millisecond)
	}
	if done, err := v.Result(ctx, "running", nil); done || err != nil {
		t.Errorf("running call = %v, %v, want it still there", done, err)
	}
}

// TestSources_Fork asserts a child that the sources fork as they load can't respond for its parent.
func TestSources_Fork(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{`import os
pid = os.fork()
if pid == 0:
    raise ValueError("child")
raised = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
`, `pid = os.fork()
if pid:
    loaded = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
def statuses(args): return [raised, loaded]
`}})
	var out []int
	if err := v.CallAndAwait(testCtx(t, 10*time.Second), "statuses", nil, &out); err != nil || !reflect.DeepEqual(out, []int{1, 0}) {
		t.Errorf("statuses of the children = %v, %v, want [1 0]", out, err)
	}
}

// TestCall_SignalFork asserts a child that Python code forks heeds SIGINT and SIGTERM, as any Python process does.
func TestCall_SignalFork(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{`import os, time
def stop(signum):
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.write(w, b"x")
        time.sleep(3)
        os._exit(42)
    os.read(r, 1)
    os.kill(pid, signum)
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
`}})
	for signum, want := range map[int]int{2: 1, 15: -15} { // SIGINT raises KeyboardInterrupt
		var status int
		if err := v.CallAndAwait(testCtx(t, 10*time.Second), "stop", signum, &status); err != nil || status != want {
			t.Errorf("signal %d = %d, %v, want %d", signum, status, err, want)
		}
	}
}

// TestStart_Requirements asserts Start installs the requirements, that a later Start of the same Venv skips the
// install, and that it installs them again if the venv is gone.
func TestStart_Requirements(t *testing.T) {
	wheel := probeWheel(t)
	// Neither venv nor pip may import what happens to be in the current directory
	t.Chdir(t.TempDir())
	for _, name := range []string{"venv.py", "pip.py"} {
		if err := os.WriteFile(name, []byte("raise SystemExit(1)\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	v := startVenv(t, Config{
		Requirements: []string{"# As in a requirements.txt", wheel + "  # a comment"},
		Sources:      []string{"import os, pyvenvprobe\ndef value(args): return pyvenvprobe.VALUE\ndef die(args): os._exit(1)\n"},
	})
	ctx := testCtx(t, 60*time.Second)
	restart := func() {
		t.Helper()
		if err := v.CallAndAwait(ctx, "die", nil, nil); !errors.Is(err, ErrDied) {
			t.Fatalf("die = %v, want ErrDied", err)
		}
		if err := v.Start(ctx); err != nil {
			t.Fatalf("Start: %v", err)
		}
		var out int
		if err := v.CallAndAwait(ctx, "value", nil, &out); err != nil || out != 1 {
			t.Errorf("value = %d, %v, want 1", out, err)
		}
	}
	// pip is not run: it would fail without the wheel
	hidden := wheel + ".hidden"
	if err := os.Rename(wheel, hidden); err != nil {
		t.Fatal(err)
	}
	restart()
	if err := os.Rename(hidden, wheel); err != nil {
		t.Fatal(err)
	}
	if err := os.RemoveAll(v.venvDir()); err != nil {
		t.Fatal(err)
	}
	restart()
}

// TestConfig_BaseDir asserts Venvs that have the same BaseDir don't share anything in it, and that each removes
// only what is its own.
func TestConfig_BaseDir(t *testing.T) {
	baseDir := filepath.Join(t.TempDir(), "with space", "base")
	cfg := Config{BaseDir: baseDir, Sources: []string{"def ok(args): return 7\n"}}
	_ = newVenv(t, cfg).Close(context.Background())
	if _, err := os.Stat(baseDir); !os.IsNotExist(err) {
		t.Errorf("BaseDir of a Venv that was not started: %v, want nothing on disk", err)
	}
	first, second := startVenv(t, cfg), startVenv(t, cfg)
	_ = first.Close(context.Background())
	if err := second.CallAndAwait(testCtx(t, 10*time.Second), "ok", nil, nil); err != nil {
		t.Errorf("call to the second after the first closed: %v", err)
	}
	mine := filepath.Join(baseDir, "mine.txt")
	if err := os.WriteFile(mine, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	_ = second.Close(context.Background())
	entries, err := os.ReadDir(baseDir)
	if err != nil || len(entries) != 1 || entries[0].Name() != "mine.txt" {
		t.Errorf("BaseDir after Close = %v, %v, want only mine.txt", entries, err)
	}
}

// TestStart_StartupOutput asserts code that runs as Python starts, before worker.py does, can print and read
// stdin without touching the frames. The import lines of a .pth file are such code.
func TestStart_StartupOutput(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{"import os\ndef ok(args): return 7\ndef die(args): os._exit(1)\n"}})
	sites, err := filepath.Glob(filepath.Join(v.venvDir(), "lib", "python*", "site-packages"))
	if err != nil || len(sites) != 1 {
		t.Fatalf("site-packages = %v, %v", sites, err)
	}
	hook := "import sys; print('startup banner', repr(sys.stdin.read()), flush=True)\n"
	if err := os.WriteFile(filepath.Join(sites[0], "startup.pth"), []byte(hook), 0o644); err != nil {
		t.Fatal(err)
	}
	ctx := testCtx(t, 15*time.Second)
	if err := v.CallAndAwait(ctx, "die", nil, nil); !errors.Is(err, ErrDied) {
		t.Fatalf("die = %v, want ErrDied", err)
	}
	if err := v.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if err := v.CallAndAwait(ctx, "ok", nil, nil); err != nil {
		t.Errorf("ok: %v", err)
	}
	if out := string(v.TailStdOut()); !strings.Contains(out, "startup banner ''") {
		t.Errorf("TailStdOut = %q, want the startup banner", out)
	}
}

// TestSources_ForkWithoutStderr asserts a forked child can't respond for its parent even if it can't report the
// exception that it raised.
func TestSources_ForkWithoutStderr(t *testing.T) {
	startVenv(t, Config{Sources: []string{`import os
pid = os.fork()
if pid == 0:
    os.close(2)
    raise ValueError("child")
assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 1
`}})
}

// TestConfig_RelativeBaseDir asserts a relative BaseDir stays what it was when New was called, even if the program
// changes its working directory.
func TestConfig_RelativeBaseDir(t *testing.T) {
	t.Chdir(t.TempDir())
	v := startVenv(t, Config{BaseDir: "pool", Sources: []string{"import os\ndef hello(args): print('hello')\ndef die(args): os._exit(1)\n"}})
	pool, err := filepath.Abs("pool")
	if err != nil {
		t.Fatal(err)
	}
	t.Chdir(t.TempDir())
	ctx := testCtx(t, 30*time.Second)
	if err := v.CallAndAwait(ctx, "die", nil, nil); !errors.Is(err, ErrDied) {
		t.Fatalf("die = %v, want ErrDied", err)
	}
	if err := v.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if entries, err := os.ReadDir(pool); err != nil || len(entries) != 1 {
		t.Errorf("BaseDir after a restart = %v, %v, want the one directory", entries, err)
	}
	_ = v.Close(context.Background())
	if entries, err := os.ReadDir(pool); err != nil || len(entries) != 0 {
		t.Errorf("BaseDir after Close = %v, %v, want it empty", entries, err)
	}
}

// TestStart_UnreportableFailure asserts a worker that can neither respond nor report why exits, even if a thread of
// Python code is running, rather than leave Start waiting.
func TestStart_UnreportableFailure(t *testing.T) {
	requirePython3(t)
	v := newVenv(t, Config{Sources: []string{`import os, threading, time
threading.Thread(target=time.sleep, args=(20,)).start()
os.close(2)
os.close(3)
`}})
	if err := v.Start(testCtx(t, 10*time.Second)); !errors.Is(err, ErrDied) {
		t.Errorf("Start = %v, want ErrDied", err)
	}
}

// TestCall_ForkInResult asserts a child that is forked as the result is encoded can't respond for its parent.
func TestCall_ForkInResult(t *testing.T) {
	v := startVenv(t, Config{Sources: []string{`import datetime, os
class Forking(datetime.date):
    def __str__(self):
        pid = os.fork()
        if pid == 0:
            if self.day == 2: raise ValueError("child")
            return "child"
        return "parent %d" % os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
def fork(day): return Forking(2026, 1, day)
`}})
	ctx := testCtx(t, 10*time.Second)
	for day, want := range map[int]string{1: "parent 0", 2: "parent 1"} {
		var out string
		if err := v.CallAndAwait(ctx, "fork", day, &out); err != nil || out != want {
			t.Errorf("fork on day %d = %q, %v, want %q", day, out, err, want)
		}
	}
}

// TestResult_Competing asserts exactly one of the competing readers of a result is told that it is done.
func TestResult_Competing(t *testing.T) {
	v := newVenv(t, Config{})
	ctx := testCtx(t, 30*time.Second)
	for range 500 {
		v.pendingMu.Lock()
		v.calls["a"] = &callEntry{done: make(chan struct{})}
		v.pendingMu.Unlock()
		v.dispatch(nil, &inboundFrame{Type: frameCallDone, CallID: "a", OK: true})
		var delivered atomic.Int32
		var wg sync.WaitGroup
		for i := range 8 {
			wg.Go(func() {
				read := v.Result
				if i%2 == 0 {
					read = v.Poll
				}
				done, err := read(ctx, "a", nil)
				if done {
					delivered.Add(1)
				}
				if done != (err == nil) || (err != nil && !errors.Is(err, ErrUnknown)) {
					t.Errorf("reader got %v, %v, want true, nil or false, ErrUnknown", done, err)
				}
			})
		}
		wg.Wait()
		if n := delivered.Load(); n != 1 || t.Failed() {
			t.Fatalf("%d readers were told that the call is done, want 1", n)
		}
	}
}
