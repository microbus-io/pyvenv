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

// Package pyvenv runs a Python virtual environment as an in-process worker for a Go program.
// The Go side spawns one long-lived Python subprocess per Venv, talks to it over
// length-prefixed JSON frames on stdin/stdout, and exposes typed Call/Await into named Python
// functions.
//
// The module is framework-agnostic and has no third-party Go dependencies. The intended
// consumer is any Go program that wants to call into Python libraries (PyTorch, pandas,
// scikit-learn, etc.) without reimplementing subprocess management, framing, and result
// tracking.
//
// Call/Await are split so that a long-running Python computation can outlive the caller's context.
// Call enqueues a function invocation and returns a callID without waiting; the Python work runs
// in the worker until completion. The returned callID is the handle for Await(ctx, callID,
// &result), which blocks until the worker finishes or ctx expires. ctx expiry on Await does not
// cancel or consume the in-flight call — a subsequent Await(callID) by the same caller (or a
// retry of a workflow task that persisted the callID) re-enters the wait. A successful Await
// consumes the result; a subsequent Await on the same callID returns ErrUnknown.
//
// Typical lifecycle:
//
//  1. Embed Python sources at compile time:
//     //go:embed *.py
//     var pyFiles embed.FS
//
//  2. Build a Venv and Start it:
//     v, err := pyvenv.New(pyvenv.Config{
//     Sources:      ReadAll(pyFiles),
//     Requirements: []string{"pandas==2.2.0"},
//     MaxWorkers:   4,
//     })
//     err = v.Start(ctx)
//
//  3. Call into Python and Await the result:
//     callID, err := v.Call(ctx, "embed", map[string]any{"text": "hello"})
//     var out struct{ Vector []float64 }
//     err = v.Await(ctx, callID, &out)
//
//     Or use the synchronous convenience helper:
//     err = v.CallAndAwait(ctx, "embed", map[string]any{"text": "hello"}, &out)
//
//  4. Tear down:
//     v.Close(ctx)
package pyvenv

import (
	"context"
	"crypto/rand"
	_ "embed"
	"encoding/hex"
	jsonv1 "encoding/json"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

//go:embed worker.py
var workerPySource []byte

// Sentinel errors returned from Call, Await, Result, Start, and helpers.
var (
	// ErrNotReady is returned when Call is invoked before Start has succeeded.
	ErrNotReady = errors.New("pyvenv: not started")
	// ErrClosed is returned when Call, Await, or Start is invoked after Close.
	ErrClosed = errors.New("pyvenv: closed")
	// ErrDied is returned when the Python subprocess exited unexpectedly.
	ErrDied = errors.New("pyvenv: python subprocess exited unexpectedly")
	// ErrUnknown is returned by Await or Result when the callID is not known to the Venv —
	// either because it was never issued, the result was already consumed by a prior Await,
	// or the result aged out of the cache.
	ErrUnknown = errors.New("pyvenv: unknown callID")
)

// State identifies an async lifecycle transition observed by a [LivenessCallback].
type State int

const (
	// StateReady fires when [Venv.Start] has successfully spawned the worker and the worker
	// has emitted its initial ready frame.
	StateReady State = iota
	// StateDied fires when the subprocess exits unexpectedly. Subsequent [Venv.Call] returns
	// [ErrDied] until [Venv.Start] is called again or [Venv.Close] terminates the Venv.
	StateDied
)

// LivenessCallback is invoked on async lifecycle transitions. The module invokes the callback
// from a goroutine it owns; do not block. A single Venv may invoke its callback multiple times
// across its lifetime (Ready then Died then Ready after a successful Start retry). Transitions are
// delivered one at a time in the order they happened, so a callback that blocks holds up the next. It
// may call Start or Close.
type LivenessCallback func(state State, err error)

// Logger is the destination for diagnostic logs (subprocess lifecycle, pip output, worker
// crashes). The minimal surface lets callers wrap any sink (slog, log, a framework's own
// logger) with a small adapter.
type Logger interface {
	LogInfo(ctx context.Context, msg string, kv ...any)
	LogError(ctx context.Context, msg string, kv ...any)
}

// Config configures a [Venv]. Zero values are sensible defaults.
type Config struct {
	// PythonInterpreter is the bootstrap interpreter used once at venv creation
	// (`<interp> -m venv ...`). After bootstrap the venv has its own pinned interpreter.
	// Default: "python3" resolved via $PATH.
	PythonInterpreter string

	// Sources is the list of Python source files to load into the worker, in order.
	// Each is compiled as a file of its own, named <Sources[i]> in tracebacks, but all run in
	// one namespace, that of a module named pyvenv_sources. The caller decides ordering
	// (typical convention: helpers first, then a main service.py last so it can reference
	// earlier names).
	Sources []string

	// Requirements is the list of pip packages to install at Start time. Empty list
	// skips the pip install pass. Identical to the lines of a requirements.txt; commas
	// and version specifiers in entries are passed through to pip as-is.
	Requirements []string

	// MaxWorkers is the size of the Python ThreadPoolExecutor that serves concurrent
	// Call requests. Default 1. Use higher values only when the Python code is
	// thread-safe and benefits from concurrent dispatch.
	MaxWorkers int

	// BaseDir is the on-disk directory holding the venv tree (`<dir>/venv/`) and the
	// worker output buffers (`<dir>/meta/`). A directory set here is kept by Close, so that a
	// later Venv can reuse the venv in it. Default: a temp directory that New creates and
	// Close removes.
	BaseDir string

	// OutputBufferKB sizes each of the two ring files per stream. Each Venv has
	// 2 * stream-count files (stdout-a, stdout-b, stderr-a, stderr-b). Default 256.
	OutputBufferKB int

	// ResultCacheTTL caps how long a completed-but-not-yet-Awaited call result lingers
	// before being evicted. Default 15 minutes. Set to a negative value to disable
	// eviction entirely (results stay until consumed or the Venv is Closed).
	ResultCacheTTL time.Duration

	// Logger receives diagnostic messages. nil → logs to stderr via [log.Default].
	Logger Logger

	// LivenessCallback observes async lifecycle transitions. nil disables the hook.
	LivenessCallback LivenessCallback
}

// Venv owns one long-lived Python subprocess and its on-disk virtualenv. Safe for concurrent
// Call from multiple goroutines.
type Venv struct {
	cfg Config

	ownsBaseDir bool // BaseDir is a temp directory that New created, which Close removes.

	// startLock serializes Start; one Start at a time per Venv. Sending takes it and receiving releases it. It
	// is a channel rather than a mutex so that waiting for it can end with a ctx.
	startLock chan struct{}

	mu       sync.Mutex
	state    venvState
	cmd      *exec.Cmd
	exit     *workerExit // the exit of cmd
	stdin    io.WriteCloser
	out      *frameQueue // frames on their way to the current worker; closed when it exits
	stdoutRW *ringWriter
	stderrRW *ringWriter

	// workerReadyOnce + workerReadyCh signal the worker's initial "ready" frame.
	// Replaced at the start of each doStart so retries after StateDied work cleanly.
	workerReadyOnce sync.Once
	workerReadyCh   chan struct{}

	// Call tracking. Each Call inserts an entry; completeCall stores the terminal result
	// and closes the entry's done channel; Await/Result observe done and atomically consume.
	pendingMu   sync.Mutex
	calls       map[string]*callEntry
	pendingOp   string
	pendingOpCh chan opResult

	// stopCleanup is closed by Close to terminate the TTL-eviction goroutine. nil before Start.
	stopCleanup chan struct{}

	// livenessQueue holds the transitions that the LivenessCallback is yet to return from.
	livenessMu    sync.Mutex
	livenessQueue []func()

	closed atomic.Bool

	// closing is canceled by Close, to interrupt a Start in progress.
	closing       context.Context
	cancelClosing context.CancelFunc
	closeDone     chan struct{} // closed when Close is done
}

type venvState int

const (
	stateInit venvState = iota
	stateStarting
	stateReady
	stateDied
	stateClosed
)

type callResult struct {
	ok      bool
	result  jsontext.Value
	errMsg  string
	errType string

	// resultErr is set when the worker's result is not valid JSON, such as one with invalid UTF-8,
	// or is nested too deeply to decode.
	resultErr error

	// sentinelErr, if non-nil, is the exact error to return to the Await/Result caller. Set
	// when the Venv tears down callers' entries on Close or Died so the caller can errors.Is
	// against ErrClosed / ErrDied.
	sentinelErr error
}

// callEntry tracks one in-flight or completed Call. done is closed when result has been
// populated (by completeCall, or by a sentinel teardown path); Await/Result block on done.
// A successful Await consumes the entry by removing it from the calls map under pendingMu;
// subsequent Awaits on the same callID return ErrUnknown.
type callEntry struct {
	funcName    string
	done        chan struct{}
	result      callResult // populated before done is closed; read-only afterward
	completedAt time.Time  // when result was stored; used for TTL eviction
}

// workerExit reports the exit of one worker subprocess. err is set before done is closed, and wraps
// [ErrDied].
type workerExit struct {
	done chan struct{}
	err  error
}

type opResult struct {
	ok      bool
	errMsg  string
	errType string
}

// New constructs a Venv. The Python subprocess is not spawned; the caller must call [Venv.Start].
func New(cfg Config) (*Venv, error) {
	if cfg.PythonInterpreter == "" {
		cfg.PythonInterpreter = "python3"
	}
	if cfg.Logger == nil {
		cfg.Logger = stdLogger{}
	}
	if cfg.MaxWorkers <= 0 {
		cfg.MaxWorkers = 1
	}
	if cfg.OutputBufferKB <= 0 {
		cfg.OutputBufferKB = 256
	}
	if cfg.ResultCacheTTL == 0 {
		cfg.ResultCacheTTL = 15 * time.Minute
	}
	ownsBaseDir := cfg.BaseDir == ""
	if ownsBaseDir {
		dir, err := os.MkdirTemp("", "pyvenv-")
		if err != nil {
			return nil, fmt.Errorf("create temp BaseDir: %w", err)
		}
		cfg.BaseDir = dir
	}
	closing, cancelClosing := context.WithCancel(context.Background())
	return &Venv{
		cfg:         cfg,
		ownsBaseDir: ownsBaseDir,
		calls:       map[string]*callEntry{},
		startLock:   make(chan struct{}, 1),

		closing:       closing,
		cancelClosing: cancelClosing,
		closeDone:     make(chan struct{}),
	}, nil
}

// Start creates the on-disk venv (skipping the create step if one is already present at
// BaseDir/venv), runs `pip install` if [Config.Requirements] is non-empty, spawns the worker,
// loads the embedded sources, and waits for the worker to emit its initial ready frame.
// Returns when the worker is ready or ctx expires. Safe to retry after [StateDied]: the on-disk
// venv is reused, pip install is skipped if the install marker is current, and a fresh worker
// is spawned.
func (v *Venv) Start(ctx context.Context) error {
	// Serialize Start: a second concurrent Start blocks until the first finishes, then
	// observes the resulting state and returns immediately if Ready.
	if v.closed.Load() {
		return ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	select {
	case v.startLock <- struct{}{}:
	case <-ctx.Done():
		if v.closed.Load() {
			return ErrClosed
		}
		return ctx.Err()
	case <-v.closing.Done():
		return ErrClosed
	}
	defer func() { <-v.startLock }()

	if v.closed.Load() {
		return ErrClosed
	}
	v.mu.Lock()
	if v.state == stateReady {
		v.mu.Unlock()
		return nil
	}
	v.state = stateStarting
	v.workerReadyOnce = sync.Once{}
	v.workerReadyCh = make(chan struct{})
	v.mu.Unlock()

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stop := context.AfterFunc(v.closing, cancel)
	defer stop()

	err := v.doStart(ctx)
	if err != nil {
		v.mu.Lock()
		v.state = stateInit
		v.mu.Unlock()
		if v.closed.Load() {
			return ErrClosed
		}
	}
	return err
}

// doStart runs the bootstrap → pip install → spawn worker → load sources → wait-ready sequence.
// On success the Venv is in stateReady and the LivenessCallback has fired with StateReady.
func (v *Venv) doStart(ctx context.Context) error {
	venvDir := filepath.Join(v.cfg.BaseDir, "venv")
	metaDir := filepath.Join(v.cfg.BaseDir, "meta")

	// Set up ring writers (idempotent — first Start creates, subsequent reuse).
	v.mu.Lock()
	if v.stdoutRW == nil {
		rw, err := newRingWriter(metaDir, "stdout", v.cfg.OutputBufferKB*1024)
		if err != nil {
			v.mu.Unlock()
			return err
		}
		v.stdoutRW = rw
	}
	if v.stderrRW == nil {
		rw, err := newRingWriter(metaDir, "stderr", v.cfg.OutputBufferKB*1024)
		if err != nil {
			v.mu.Unlock()
			return err
		}
		v.stderrRW = rw
	}
	v.mu.Unlock()

	// Bootstrap the venv if needed. The marker is there only while the venv is being created, so finding it
	// means that an earlier creation was interrupted, which can leave a python binary with no pip.
	creatingPath := filepath.Join(metaDir, ".creating")
	requirementsPath := filepath.Join(metaDir, ".requirements")
	_, err := os.Stat(creatingPath)
	interrupted := err == nil
	if interrupted || !venvBinaryExists(venvDir) {
		v.logInfo(ctx, "creating venv", "dir", venvDir)
		if err := os.WriteFile(creatingPath, nil, 0o644); err != nil {
			return fmt.Errorf("create venv: %w", err)
		}
		// A new venv has none of the packages that the marker lists
		if err := os.Remove(requirementsPath); err != nil && !os.IsNotExist(err) {
			return fmt.Errorf("create venv: %w", err)
		}
		if err := v.run(ctx, v.cfg.PythonInterpreter, "-m", "venv", "--clear", venvDir); err != nil {
			return fmt.Errorf("create venv: %w", err)
		}
		if err := os.Remove(creatingPath); err != nil {
			return fmt.Errorf("create venv: %w", err)
		}
	}

	// Run pip install if Requirements changed since the last successful install.
	if len(v.cfg.Requirements) > 0 {
		want := strings.Join(v.cfg.Requirements, "\n")
		got, _ := os.ReadFile(requirementsPath)
		if string(got) != want {
			// Only their number, since a requirement can be a URL with credentials in it
			v.logInfo(ctx, "pip install", "packages", len(v.cfg.Requirements))
			// An install that fails can leave the venv changed, so the marker no longer describes it
			_ = os.Remove(requirementsPath)
			args := append([]string{"install"}, v.cfg.Requirements...)
			if err := v.run(ctx, pipPath(venvDir), args...); err != nil {
				return fmt.Errorf("pip install: %w", err)
			}
			_ = os.WriteFile(requirementsPath, []byte(want), 0o644)
		}
	}

	// Write worker.py and spawn it.
	workerPath := filepath.Join(metaDir, "worker.py")
	if err := os.WriteFile(workerPath, workerPySource, 0o644); err != nil {
		return fmt.Errorf("write worker.py: %w", err)
	}
	cmd := exec.Command(pythonPath(venvDir),
		workerPath,
		"--max-workers", strconv.Itoa(v.cfg.MaxWorkers),
	)
	// Pipes for the frames, for stderr, and for whatever Python code prints, which the worker sees as file
	// descriptor 3. They are not made by cmd because its Wait would close them, along with any result
	// that the worker wrote before it exited and that was not read yet.
	var readers, writers [3]*os.File
	closeAll := func(files [3]*os.File) {
		for _, f := range files {
			if f != nil {
				_ = f.Close()
			}
		}
	}
	for i := range readers {
		readers[i], writers[i], err = os.Pipe()
		if err != nil {
			closeAll(readers)
			closeAll(writers)
			return err
		}
	}
	framesR, stderrR, printsR := readers[0], readers[1], readers[2]
	cmd.Stdout, cmd.Stderr, cmd.ExtraFiles = writers[0], writers[1], writers[2:]
	stdin, err := cmd.StdinPipe()
	if err == nil {
		err = cmd.Start()
	}
	closeAll(writers) // the child holds its own copies; ours would keep the readers from reaching EOF
	if err != nil {
		closeAll(readers)
		return fmt.Errorf("start worker: %w", err)
	}

	out := newFrameQueue()
	exit := &workerExit{done: make(chan struct{})}
	v.mu.Lock()
	v.cmd = cmd
	v.exit = exit
	v.stdin = stdin
	v.out = out
	stdoutRW := v.stdoutRW
	stderrRW := v.stderrRW
	v.mu.Unlock()

	// Start the TTL-eviction goroutine if eviction is enabled and one isn't already running.
	v.mu.Lock()
	if v.stopCleanup == nil && v.cfg.ResultCacheTTL > 0 {
		v.stopCleanup = make(chan struct{})
		go v.cleanupLoop(v.stopCleanup, v.cfg.ResultCacheTTL)
	}
	v.mu.Unlock()

	// Forward Python's printed output and stderr to the rings. The goroutines use captured writers
	// because Close clears the fields.
	var reading sync.WaitGroup
	reading.Go(func() { _, _ = io.Copy(stdoutRW, printsR) })
	reading.Go(func() { _, _ = io.Copy(stderrRW, stderrR) })
	reading.Go(func() { v.readLoop(framesR) })
	drained := make(chan struct{})
	go func() {
		reading.Wait()
		close(drained)
	}()
	// drain is called once the worker has exited, to read what is left in the pipes and close them
	drain := func() {
		select {
		case <-drained:
		case <-time.After(drainTimeout):
		case <-v.closing.Done():
		}
		closeAll(readers)
	}
	go v.waitLoop(cmd, exit, out, drain)
	go func() {
		if err := out.writeTo(stdin); err != nil {
			// The worker is gone or going. waitLoop fails its calls.
			out.close(fmt.Errorf("%w: %v", ErrDied, err))
		}
	}()

	// abandon kills the partially-started worker and waits for it to exit, so that none of it is left
	// to interfere with the worker of a retry.
	abandon := func() {
		_ = stdin.Close()
		_ = cmd.Process.Kill()
		<-exit.done
	}

	// Wait for worker's ready frame.
	if err := v.waitReady(ctx, exit); err != nil {
		abandon()
		return fmt.Errorf("waiting for worker ready: %w", err)
	}

	// Load embedded sources via one Define frame.
	if len(v.cfg.Sources) > 0 {
		if err := v.define(ctx, v.cfg.Sources, out, exit); err != nil {
			abandon()
			return fmt.Errorf("define sources: %w", err)
		}
	}

	// waitLoop closes exit.done before it takes the lock to look at the state, so a worker that exits
	// around now is seen either here or there.
	v.mu.Lock()
	select {
	case <-exit.done:
		v.mu.Unlock()
		return fmt.Errorf("start worker: %w", exit.err)
	default:
	}
	v.state = stateReady
	v.fireLiveness(StateReady, nil)
	v.mu.Unlock()
	return nil
}

// drainTimeout bounds the wait for the worker's pipes to reach EOF after it exits. A subprocess that Python
// code started and that outlives the worker can hold them open.
const drainTimeout = 2 * time.Second

// run runs a command to completion with its output going to the rings. When ctx ends, the command is killed
// along with its subprocesses, such as the compilers of a pip build, and the error wraps ctx.Err().
func (v *Venv) run(ctx context.Context, name string, args ...string) error {
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Stdout = v.stdoutRW
	cmd.Stderr = v.stderrRW
	killGroupOnCancel(cmd)
	// Bounds the wait for a subprocess that escaped the group and still holds the output pipes
	cmd.WaitDelay = 2 * time.Second
	err := cmd.Run()
	if err != nil && ctx.Err() != nil {
		return fmt.Errorf("%w: %v", ctx.Err(), err)
	}
	if errors.Is(err, exec.ErrWaitDelay) {
		return nil // the command itself succeeded
	}
	return err
}

// readLoop dispatches incoming frames until the worker's stdout closes.
func (v *Venv) readLoop(r io.Reader) {
	_ = readFrames(r, v.dispatch)
}

// waitLoop blocks on the subprocess's exit and transitions to stateDied on unexpected exit, after the
// frames that the worker wrote before it exited are dispatched.
// The Died callback only fires when the worker had previously reached stateReady - dying
// before Ready is treated as a Start failure and surfaces via Start's return error rather
// than via the liveness callback (no point telling the caller "it died" when they were
// never told "it was ready").
func (v *Venv) waitLoop(cmd *exec.Cmd, exit *workerExit, out *frameQueue, drain func()) {
	diedErr := ErrDied
	if waitErr := cmd.Wait(); waitErr != nil {
		diedErr = fmt.Errorf("%w: %v", ErrDied, waitErr)
	}
	drain()
	exit.err = diedErr
	close(exit.done)
	// Closed before the pending calls are failed below, so that a Call either is among them or gets an error.
	out.close(diedErr)
	v.mu.Lock()
	// A failed Start returns once exit.done is closed, so a retry can have replaced this worker by now
	if v.state != stateReady || v.exit != exit {
		v.mu.Unlock()
		return
	}
	v.state = stateDied

	// The lock is held until the calls are marked, so that a Start that retries can't have calls of the new
	// worker among them.
	//
	// Mark all pending calls as died. Entries remain in the map so a waiter still parked on
	// Await sees ErrDied via the consume path; a TTL pass eventually reaps any that no one
	// Awaits.
	v.pendingMu.Lock()
	for _, entry := range v.calls {
		select {
		case <-entry.done:
			// already terminal; leave the prior result in place
		default:
			entry.result = callResult{sentinelErr: diedErr}
			entry.completedAt = time.Now()
			close(entry.done)
		}
	}
	opCh := v.pendingOpCh
	v.pendingOp = ""
	v.pendingOpCh = nil
	v.pendingMu.Unlock()
	if opCh != nil {
		select {
		case opCh <- opResult{ok: false, errMsg: ErrDied.Error()}:
		default:
		}
		close(opCh)
	}
	v.fireLiveness(StateDied, diedErr)
	v.mu.Unlock()
}

// dispatch routes a single received frame to the appropriate handler.
func (v *Venv) dispatch(frame *inboundFrame) {
	if frame.decodeErr != nil {
		v.logError(context.Background(), "worker sent a malformed frame",
			"type", frame.Type, "callID", frame.CallID, "error", frame.decodeErr)
	}
	if frame.Traceback != "" {
		// Written before the waiter is released, so that TailStdErr has it once Await or Start returns.
		v.mu.Lock()
		stderrRW := v.stderrRW
		v.mu.Unlock()
		if stderrRW != nil {
			_, _ = stderrRW.Write([]byte(frame.Traceback))
		}
	}
	switch frame.Type {
	case frameReady:
		v.workerReadyOnce.Do(func() {
			close(v.workerReady())
		})
	case frameOpDone:
		v.completeOp(frame.OpID, opResult{ok: frame.OK, errMsg: frame.ErrorMessage, errType: frame.ErrorType})
	case frameCallDone:
		res := callResult{ok: frame.OK, errMsg: frame.ErrorMessage, errType: frame.ErrorType}
		if frame.decodeErr != nil {
			res.resultErr = frame.decodeErr
		} else if frame.OK {
			res.result, res.resultErr = normalizeFloats(frame.Result)
		}
		v.completeCall(frame.CallID, res)
	case frameError:
		v.logError(context.Background(), "worker reported error",
			"errorType", frame.ErrorType, "errorMessage", frame.ErrorMessage)
	}
}

// workerReady is a getter that captures the ready channel under the mutex so the read inside
// workerReadyOnce.Do sees a consistent value across Start retries.
func (v *Venv) workerReady() chan struct{} {
	v.mu.Lock()
	defer v.mu.Unlock()
	return v.workerReadyCh
}

// waitReady blocks until the worker's ready frame arrives, the worker exits, or ctx expires.
func (v *Venv) waitReady(ctx context.Context, exit *workerExit) error {
	select {
	case <-v.workerReady():
		return nil
	case <-exit.done:
		return exit.err
	case <-ctx.Done():
		return ctx.Err()
	}
}

// define sends one define frame carrying the Python sources and waits for the
// matching op_done frame. It returns early if the worker exits.
func (v *Venv) define(ctx context.Context, sources []string, out *frameQueue, exit *workerExit) error {
	opID := randID()
	ch := make(chan opResult, 1)

	v.pendingMu.Lock()
	v.pendingOp = opID
	v.pendingOpCh = ch
	v.pendingMu.Unlock()

	frame, err := encodeFrame(map[string]any{
		"type":    frameDefine,
		"opID":    opID,
		"sources": sources,
	})
	if err == nil {
		err = out.push(frame)
	}
	if err != nil {
		v.pendingMu.Lock()
		v.pendingOp = ""
		v.pendingOpCh = nil
		v.pendingMu.Unlock()
		return err
	}

	select {
	case res := <-ch:
		if !res.ok {
			return fmt.Errorf("define failed: %s: %s", res.errType, res.errMsg)
		}
		return nil
	case <-exit.done:
		return exit.err
	case <-ctx.Done():
		return ctx.Err()
	}
}

// completeOp delivers the result of a pending state op (define) to its waiter.
func (v *Venv) completeOp(opID string, res opResult) {
	v.pendingMu.Lock()
	if v.pendingOp != opID {
		v.pendingMu.Unlock()
		return
	}
	ch := v.pendingOpCh
	v.pendingOp = ""
	v.pendingOpCh = nil
	v.pendingMu.Unlock()
	if ch != nil {
		select {
		case ch <- res:
		default:
		}
		close(ch)
	}
}

// Call asynchronously invokes a named Python function with the given JSON-marshaled args.
// Returns a callID that the caller passes to [Venv.Await] or [Venv.Result] to retrieve the
// result. Call does not block on Python execution; it validates state, registers the call,
// queues one frame for the worker, and returns. It does not consult ctx.
//
// The Python work runs to completion in the worker regardless of whether the caller's ctx
// expires before Await returns. A subsequent Await(callID) — including one from a separate
// goroutine or after a workflow-task retry that persisted the callID — re-enters the wait
// and receives the result once Python finishes.
//
// May be called from multiple goroutines concurrently. Each in-flight Call consumes one slot
// in the Python [Config.MaxWorkers] thread pool; additional calls queue inside the worker.
func (v *Venv) Call(ctx context.Context, funcName string, args any) (callID string, err error) {
	if v.closed.Load() {
		return "", ErrClosed
	}
	v.mu.Lock()
	state := v.state
	out := v.out
	v.mu.Unlock()
	switch state {
	case stateInit, stateStarting:
		return "", ErrNotReady
	case stateDied:
		return "", ErrDied
	case stateClosed:
		return "", ErrClosed
	}

	callID = randID()
	frame, err := encodeFrame(callFrame{Type: frameCall, CallID: callID, Func: funcName, Args: args})
	if err != nil {
		return "", err
	}
	entry := &callEntry{
		funcName: funcName,
		done:     make(chan struct{}),
	}
	v.pendingMu.Lock()
	v.calls[callID] = entry
	v.pendingMu.Unlock()

	err = out.push(frame)
	if err != nil {
		v.pendingMu.Lock()
		delete(v.calls, callID)
		v.pendingMu.Unlock()
		return "", err
	}
	return callID, nil
}

// Await blocks until the call identified by callID completes or ctx expires. On successful
// delivery the result is unmarshaled into *result and the entry is consumed — subsequent
// Awaits on the same callID return [ErrUnknown]. On Python failure, Await returns an error
// whose message includes the Python exception type and message and the entry is consumed.
// On ctx expiry, Await returns ctx.Err() without consuming the entry; a later Await may
// re-enter the wait.
//
// Returns [ErrUnknown] when callID is not known to this Venv (never issued, already
// consumed, or evicted by the result cache's TTL).
//
// Pass result = nil when the caller does not care about the unmarshaled value.
func (v *Venv) Await(ctx context.Context, callID string, result any) error {
	v.pendingMu.Lock()
	entry, ok := v.calls[callID]
	v.pendingMu.Unlock()
	if !ok {
		return v.unknownErr()
	}

	select {
	case <-entry.done:
		return v.consume(callID, entry, result)
	case <-ctx.Done():
	}
	// Both can be ready, in which case the result is delivered
	select {
	case <-entry.done:
		return v.consume(callID, entry, result)
	default:
		return ctx.Err()
	}
}

// Result is the non-blocking sibling of [Venv.Await]. If a terminal result is available it is
// consumed and unmarshaled into *result (or returned via err when Python raised). If the call
// is still running, returns ready=false, err=nil without consuming. If callID is unknown,
// returns ready=false, err=[ErrUnknown].
//
// As with Await, a successful delivery (ready=true) consumes the entry; subsequent Result or
// Await on the same callID returns [ErrUnknown].
func (v *Venv) Result(ctx context.Context, callID string, result any) (ready bool, err error) {
	v.pendingMu.Lock()
	entry, ok := v.calls[callID]
	v.pendingMu.Unlock()
	if !ok {
		return false, v.unknownErr()
	}

	select {
	case <-entry.done:
		return true, v.consume(callID, entry, result)
	default:
		return false, nil
	}
}

// pollBudgetFraction is the share of ctx's remaining time that [Venv.Poll] spends waiting, leaving the rest
// for the caller to act on a still-running outcome before ctx expires.
const pollBudgetFraction = 4.0 / 5.0

// Poll waits for the call identified by callID for most of ctx's remaining time, then reports whether it
// completed. If the call completes within that window, the result is consumed and unmarshaled into *result
// exactly as with [Venv.Await], and done is true; a Python failure is returned as err, also with done true.
// If the window ends first, Poll returns done=false and a nil error without consuming the entry, so a later
// Poll or Await on the same callID re-enters the wait.
//
// The window is [pollBudgetFraction] of the time until ctx's deadline, which leaves the caller time to act on
// a still-running call, such as a workflow task arming a retry that rejoins the call, before its own deadline
// passes. A ctx with no deadline is waited on in full, as with Await. If ctx is already done, or is canceled
// during the wait, Poll returns ctx.Err() with done false.
//
// Returns [ErrUnknown] when callID is not known to this Venv.
func (v *Venv) Poll(ctx context.Context, callID string, result any) (done bool, err error) {
	v.pendingMu.Lock()
	entry, ok := v.calls[callID]
	v.pendingMu.Unlock()
	if !ok {
		return false, v.unknownErr()
	}

	// A completed call is delivered even when ctx has no time left
	select {
	case <-entry.done:
		return true, v.consume(callID, entry, result)
	default:
	}
	err = ctx.Err()
	if err != nil {
		return false, err
	}

	var window <-chan time.Time
	if deadline, ok := ctx.Deadline(); ok {
		timer := time.NewTimer(time.Duration(float64(time.Until(deadline)) * pollBudgetFraction))
		defer timer.Stop()
		window = timer.C
	}
	select {
	case <-entry.done:
		return true, v.consume(callID, entry, result)
	case <-window:
		return false, nil
	case <-ctx.Done():
		return false, ctx.Err()
	}
}

// CallAndAwait is the synchronous convenience shape: Call followed by Await on the same
// goroutine. Use it when the caller is happy to block for the duration of the Python work
// and does not need to hand the callID across a context boundary (e.g. a workflow task
// retry, or a separate progress-tracking goroutine).
//
// If ctx ends first, the Python function still runs to completion but its result is discarded, since
// the caller has no callID to claim it with.
func (v *Venv) CallAndAwait(ctx context.Context, funcName string, args, result any) error {
	callID, err := v.Call(ctx, funcName, args)
	if err != nil {
		return err
	}
	err = v.Await(ctx, callID, result)
	if err != nil {
		// Unless ctx ended, Await already removed the entry
		v.pendingMu.Lock()
		delete(v.calls, callID)
		v.pendingMu.Unlock()
	}
	return err
}

// unknownErr is the error for a callID that has no entry: [ErrClosed] after Close, which drops them all.
func (v *Venv) unknownErr() error {
	if v.closed.Load() {
		return ErrClosed
	}
	return ErrUnknown
}

// consume atomically removes the entry from the calls map and translates its result into an
// Await/Result return value. The atomic check-then-delete ensures that two concurrent Awaits
// on the same callID deliver to exactly one caller; the other sees the entry gone and
// returns [ErrUnknown]. (The framework does not normally create concurrent Awaits — workflow
// retries are sequential and Fork starts from a committed checkpoint — but the property
// holds for any caller that constructs the race deliberately.)
func (v *Venv) consume(callID string, entry *callEntry, result any) error {
	v.pendingMu.Lock()
	_, stillThere := v.calls[callID]
	if !stillThere {
		v.pendingMu.Unlock()
		return v.unknownErr()
	}
	delete(v.calls, callID)
	v.pendingMu.Unlock()

	res := entry.result
	if res.sentinelErr != nil {
		return res.sentinelErr
	}
	if !res.ok {
		return fmt.Errorf("python call %s failed: %s: %s", entry.funcName, res.errType, res.errMsg)
	}
	if result == nil {
		return nil
	}
	if res.resultErr != nil {
		return fmt.Errorf("python call %s returned an invalid result: %w", entry.funcName, res.resultErr)
	}
	return json.Unmarshal(res.result, result, jsonv1.FormatDurationAsNano(true))
}

// completeCall is invoked by the dispatch goroutine when a call_done frame arrives. It stores
// the terminal result on the entry and signals waiters by closing done. The entry is not
// removed here; consumption happens in [Venv.Await] / [Venv.Result] so that a caller that
// hasn't reached its Await yet can still observe the result, and TTL eviction has visibility
// to age out orphan results.
func (v *Venv) completeCall(callID string, res callResult) {
	v.pendingMu.Lock()
	defer v.pendingMu.Unlock()
	entry, ok := v.calls[callID]
	if !ok {
		return
	}
	select {
	case <-entry.done:
		// Close or the worker's death already failed this call while its frame was being read
		return
	default:
	}
	entry.result = res
	entry.completedAt = time.Now()
	close(entry.done)
}

// cleanupLoop is the background TTL evictor. It scans completed-but-not-consumed entries
// once per ttl/2 (so an entry's worst-case lingering time is ttl + ttl/2) and drops any
// whose completedAt + ttl is in the past. Stops when stopCleanup is closed by [Venv.Close].
func (v *Venv) cleanupLoop(stop <-chan struct{}, ttl time.Duration) {
	interval := ttl / 2
	if interval < time.Second {
		interval = time.Second
	}
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-stop:
			return
		case now := <-t.C:
			cutoff := now.Add(-ttl)
			v.pendingMu.Lock()
			for callID, entry := range v.calls {
				select {
				case <-entry.done:
					if entry.completedAt.Before(cutoff) {
						delete(v.calls, callID)
					}
				default:
				}
			}
			v.pendingMu.Unlock()
		}
	}
}

// Ready reports whether the worker is up and accepting Call.
func (v *Venv) Ready() bool {
	v.mu.Lock()
	defer v.mu.Unlock()
	return v.state == stateReady
}

// TailStdOut returns the most recent stdout from the worker, up to 2 * OutputBufferKB bytes.
// Pull-based; cheap. Returns nil before Start and after Close.
func (v *Venv) TailStdOut() []byte {
	v.mu.Lock()
	rw := v.stdoutRW
	v.mu.Unlock()
	if rw == nil {
		return nil
	}
	return rw.Tail()
}

// TailStdErr returns the most recent stderr from the worker, along with the tracebacks of failed calls.
func (v *Venv) TailStdErr() []byte {
	v.mu.Lock()
	rw := v.stderrRW
	v.mu.Unlock()
	if rw == nil {
		return nil
	}
	return rw.Tail()
}

// Close kills the subprocess, closes the ring writers, and marks the Venv terminal. It removes
// the temp directory that New created, but not a [Config.BaseDir] that the caller set. A Start in
// progress is interrupted and returns [ErrClosed]. In-flight Await returns [ErrClosed].
// Results that were not claimed are dropped.
//
// Idempotent. A Close while another is in progress waits for it to finish, or returns ctx.Err() if ctx
// ends first.
func (v *Venv) Close(ctx context.Context) error {
	if !v.closed.CompareAndSwap(false, true) {
		select {
		case <-v.closeDone:
			return nil
		case <-ctx.Done():
		}
		// Both can be ready, in which case the Venv is closed
		select {
		case <-v.closeDone:
			return nil
		default:
			return ctx.Err()
		}
	}
	defer close(v.closeDone)
	// Interrupt a Start in progress and wait for it to return, so that it can't go on to spawn a worker
	// or to write to BaseDir after they are cleaned up here. A Start from now on returns ErrClosed.
	v.cancelClosing()
	v.startLock <- struct{}{}
	defer func() { <-v.startLock }()

	v.mu.Lock()
	v.state = stateClosed
	cmd := v.cmd
	exit := v.exit
	stdin := v.stdin
	out := v.out
	stdoutRW := v.stdoutRW
	stderrRW := v.stderrRW
	stopCleanup := v.stopCleanup
	v.cmd = nil
	v.stdin = nil
	v.stdoutRW = nil
	v.stderrRW = nil
	v.stopCleanup = nil
	baseDir := v.cfg.BaseDir
	v.mu.Unlock()

	if stopCleanup != nil {
		close(stopCleanup)
	}
	if out != nil {
		out.close(ErrClosed)
	}
	if stdin != nil {
		_ = stdin.Close()
	}
	if cmd != nil && cmd.Process != nil {
		_ = cmd.Process.Kill()
	}
	if stdoutRW != nil {
		_ = stdoutRW.Close()
	}
	if stderrRW != nil {
		_ = stderrRW.Close()
	}

	// Wake parked Awaits, and let go of every entry, since a caller may hold on to a closed Venv. An Await
	// that wakes, or that comes later, finds no entry and returns ErrClosed.
	v.pendingMu.Lock()
	for _, entry := range v.calls {
		select {
		case <-entry.done:
			// already terminal
		default:
			entry.result = callResult{sentinelErr: ErrClosed}
			entry.completedAt = time.Now()
			close(entry.done)
		}
	}
	v.calls = map[string]*callEntry{}
	v.pendingMu.Unlock()

	// A worker that is still exiting could write to BaseDir while it is removed
	if exit != nil {
		select {
		case <-exit.done:
		case <-ctx.Done():
		}
	}
	if v.ownsBaseDir {
		_ = os.RemoveAll(baseDir)
	}
	return nil
}

// fireLiveness queues a transition for the LivenessCallback. The caller holds v.mu since it changed the
// state, so that transitions are queued in the order they happened. One goroutine at a time delivers them, off
// the caller's goroutine so that slow user code doesn't block the dispatch / wait loops.
func (v *Venv) fireLiveness(state State, err error) {
	cb := v.cfg.LivenessCallback
	if cb == nil {
		return
	}
	v.livenessMu.Lock()
	defer v.livenessMu.Unlock()
	v.livenessQueue = append(v.livenessQueue, func() { cb(state, err) })
	if len(v.livenessQueue) == 1 {
		go v.deliverLiveness()
	}
}

// deliverLiveness runs the queued callbacks in order until none is left. A callback stays in the queue while
// it runs, which tells fireLiveness that a delivery is in progress.
func (v *Venv) deliverLiveness() {
	v.livenessMu.Lock()
	defer v.livenessMu.Unlock()
	for len(v.livenessQueue) > 0 {
		deliver := v.livenessQueue[0]
		v.livenessMu.Unlock()
		deliver()
		v.livenessMu.Lock()
		v.livenessQueue = v.livenessQueue[1:]
	}
}

func (v *Venv) logInfo(ctx context.Context, msg string, kv ...any) {
	v.cfg.Logger.LogInfo(ctx, msg, kv...)
}

func (v *Venv) logError(ctx context.Context, msg string, kv ...any) {
	v.cfg.Logger.LogError(ctx, msg, kv...)
}

// stdLogger is the default [Logger]. It writes to [log.Default].
type stdLogger struct{}

func (stdLogger) LogInfo(ctx context.Context, msg string, kv ...any) {
	log.Print(formatLog("INFO", msg, kv))
}

func (stdLogger) LogError(ctx context.Context, msg string, kv ...any) {
	log.Print(formatLog("ERROR", msg, kv))
}

func formatLog(level string, msg string, kv []any) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "%s pyvenv: %s", level, msg)
	for i := 0; i+1 < len(kv); i += 2 {
		fmt.Fprintf(&sb, " %v=%q", kv[i], fmt.Sprint(kv[i+1]))
	}
	return sb.String()
}

// --- helpers ---

func pythonPath(venvDir string) string {
	return filepath.Join(venvDir, "bin", "python")
}

func pipPath(venvDir string) string {
	return filepath.Join(venvDir, "bin", "pip")
}

func venvBinaryExists(venvDir string) bool {
	_, err := os.Stat(pythonPath(venvDir))
	return err == nil
}

func randID() string {
	var buf [16]byte
	_, _ = rand.Read(buf[:])
	return hex.EncodeToString(buf[:])
}
