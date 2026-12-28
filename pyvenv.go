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
// length-prefixed JSON frames over pipes, and exposes typed Call/Await into named Python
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
//     var out struct {
//     Vector []float64 `json:"vector"`
//     }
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
	"log"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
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
	// ErrInUse is returned by Start when another Venv, of this process or another, has started in the
	// same [Config.BaseDir] and is not closed yet. Start can be tried again.
	ErrInUse = errors.New("pyvenv: BaseDir is in use by another Venv")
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
// logger) with a small adapter. It may call Close but not Start.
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
	// skips the pip install pass. Each entry is a line of a requirements.txt, and pip reads
	// them from such a file, so comments, options that a file may have and ${VAR} references
	// work, but options of the command line alone, such as --upgrade, do not. A relative path
	// in a -r or -c line is relative to <BaseDir>/meta.
	//
	// The install is skipped if the entries are the same as those last installed in BaseDir,
	// unless they have a -r or -c line or a ${VAR} reference, whose targets can change. Then
	// pip runs on each Start. A change in the files of a local path is not noticed.
	//
	// The entries are saved in BaseDir, readable by other users if BaseDir is. Keep
	// credentials out of them with ${VAR}. Even so, pip may print a URL with the credentials
	// in it, and what it prints is in TailStdOut, TailStdErr and the files behind them.
	Requirements []string

	// MaxWorkers is the size of the Python ThreadPoolExecutor that serves concurrent
	// Call requests. Default 1. Use higher values only when the Python code is
	// thread-safe and benefits from concurrent dispatch.
	MaxWorkers int

	// BaseDir is the on-disk directory holding the venv tree (`<dir>/venv/`) and the
	// worker output buffers (`<dir>/meta/`). A directory set here is kept by Close, so that a
	// later Venv can reuse the venv in it, but only one Venv at a time can: Start returns
	// [ErrInUse] until the other one is closed. Default: a temp directory that New creates and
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
	worker   *worker // the current one, which may have exited; nil before Start and after Close
	stdoutRW *ringWriter
	stderrRW *ringWriter
	lock     *os.File // held on BaseDir from Start to Close

	// Call tracking. Each Call inserts an entry; completeCall stores the terminal result
	// and closes the entry's done channel; Await/Result observe done and atomically consume.
	pendingMu sync.Mutex
	calls     map[string]*callEntry

	cleanupOnce sync.Once // starts cleanupLoop on the first Start

	// livenessQueue holds the transitions that the LivenessCallback is yet to return from.
	livenessMu    sync.Mutex
	livenessQueue []func()

	closed atomic.Bool

	// closing is canceled by Close, to interrupt a Start in progress and to end cleanupLoop.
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
	err      error          // fails the call: the exception that Python raised, or ErrDied
	value    jsontext.Value // as the worker wrote it
	valueErr error          // set when value could not be decoded; matters only to a caller that wants the value
}

// callEntry tracks one in-flight or completed Call. done is closed when result has been
// populated, by the worker's response, its death or Close; Await/Result block on done.
// A successful Await consumes the entry by removing it from the calls map under pendingMu;
// subsequent Awaits on the same callID return ErrUnknown.
type callEntry struct {
	funcName    string
	done        chan struct{}
	result      callResult // populated before done is closed; read-only afterward
	completedAt time.Time  // when result was stored; used for TTL eviction
}

// complete records the outcome of the call and wakes its waiters. The first outcome stands: a frame can still be
// read after the worker's death has failed the call. The caller holds pendingMu.
func (e *callEntry) complete(res callResult) {
	select {
	case <-e.done:
		return
	default:
	}
	e.result = res
	e.completedAt = time.Now()
	close(e.done)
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
	if cfg.OutputBufferKB > math.MaxInt/1024 {
		return nil, fmt.Errorf("OutputBufferKB %d is too large", cfg.OutputBufferKB)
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
	err := v.start(ctx)
	if err != nil && v.closed.Load() {
		return ErrClosed // whatever else went wrong
	}
	return err
}

func (v *Venv) start(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	// Serialize Start: a second concurrent Start blocks until the first finishes, then
	// observes the resulting state and returns immediately if Ready.
	select {
	case v.startLock <- struct{}{}:
	case <-ctx.Done():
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
	}
	return err
}

// doStart gets the venv ready, spawns a worker and has it load the sources. On success the Venv is in
// stateReady and the LivenessCallback has been told.
func (v *Venv) doStart(ctx context.Context) error {
	if err := v.openMeta(); err != nil {
		return err
	}
	if err := v.ensureVenv(ctx); err != nil {
		return fmt.Errorf("create venv: %w", err)
	}
	if err := v.installRequirements(ctx); err != nil {
		return fmt.Errorf("pip install: %w", err)
	}
	if v.cfg.ResultCacheTTL > 0 {
		v.cleanupOnce.Do(func() { go v.cleanupLoop(v.cfg.ResultCacheTTL) })
	}
	w, err := v.spawnWorker()
	if err != nil {
		return err
	}
	if err := w.load(ctx, v.cfg.Sources); err != nil {
		w.kill()
		<-w.exited
		return fmt.Errorf("load sources: %w", err)
	}

	// waitLoop closes w.exited before it takes the lock to look at the state, so a worker that exits
	// around now is seen either here or there.
	v.mu.Lock()
	defer v.mu.Unlock()
	select {
	case <-w.exited:
		return fmt.Errorf("start worker: %w", w.exitErr)
	default:
	}
	v.state = stateReady
	v.fireLiveness(StateReady, nil)
	return nil
}

func (v *Venv) venvDir() string {
	return filepath.Join(v.cfg.BaseDir, "venv")
}

func (v *Venv) metaPath(name string) string {
	return filepath.Join(v.cfg.BaseDir, "meta", name)
}

// openMeta locks BaseDir, creates the meta directory and opens the rings in it, unless a prior Start did and nothing
// has deleted them since, as a cleaner of temp files may.
func (v *Venv) openMeta() error {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.stdoutRW != nil {
		if v.stdoutRW.intact() && v.stderrRW.intact() {
			return nil
		}
		_ = v.stdoutRW.Close()
		_ = v.stderrRW.Close()
		v.stdoutRW, v.stderrRW = nil, nil
	}
	// BaseDir may be another directory by now, so the lock is taken anew
	_ = v.lock.Close() // harmless if nil
	v.lock = nil

	perm := os.FileMode(0o755)
	if v.ownsBaseDir {
		perm = 0o700 // as MkdirTemp made it
	}
	if err := os.MkdirAll(v.cfg.BaseDir, perm); err != nil {
		return err
	}
	// Locked before anything in it is touched, since it may belong to another Venv
	var err error
	v.lock, err = lockDir(v.cfg.BaseDir)
	if err != nil {
		return fmt.Errorf("lock BaseDir %s: %w", v.cfg.BaseDir, err)
	}
	stdoutRW, err := newRingWriter(v.metaPath(""), "stdout", v.cfg.OutputBufferKB*1024)
	if err != nil {
		return err
	}
	stderrRW, err := newRingWriter(v.metaPath(""), "stderr", v.cfg.OutputBufferKB*1024)
	if err != nil {
		_ = stdoutRW.Close()
		return err
	}
	v.stdoutRW, v.stderrRW = stdoutRW, stderrRW
	return nil
}

// Markers in the meta directory
const (
	creatingMarker     = ".creating"     // there only while the venv is being created
	requirementsMarker = ".requirements" // the requirements that are installed in the venv
)

// ensureVenv creates the venv unless there is one. Finding the creatingMarker means that an earlier creation
// was interrupted, which can leave a python binary with no pip.
func (v *Venv) ensureVenv(ctx context.Context) error {
	_, err := os.Stat(v.metaPath(creatingMarker))
	interrupted := err == nil
	if !interrupted && venvBinaryExists(v.venvDir()) {
		return nil
	}
	v.logStart(ctx, "creating venv", "dir", v.venvDir())
	if err := os.WriteFile(v.metaPath(creatingMarker), nil, 0o644); err != nil {
		return err
	}
	// A new venv has none of the packages that the marker lists
	if err := os.Remove(v.metaPath(requirementsMarker)); err != nil && !os.IsNotExist(err) {
		return err
	}
	if err := v.run(ctx, v.cfg.PythonInterpreter, "-m", "venv", "--clear", v.venvDir()); err != nil {
		return err
	}
	return os.Remove(v.metaPath(creatingMarker))
}

// indirectRequirement matches requirements that depend on something other than their own text: another file, or
// an environment variable. An option can follow others on its line, be quoted, or be abbreviated. A match too many
// only costs a run of pip.
var indirectRequirement = regexp.MustCompile(`(^|\s)["']?(-r|-c|--requirem|--c)|\$\{`)

// installRequirements runs pip install if the requirements changed since the last successful install, or if
// their text alone can't tell.
func (v *Venv) installRequirements(ctx context.Context) error {
	if len(v.cfg.Requirements) == 0 {
		return nil
	}
	want := strings.Join(v.cfg.Requirements, "\n")
	got, _ := os.ReadFile(v.metaPath(requirementsMarker))
	if string(got) == want && !indirectRequirement.MatchString(want) {
		return nil
	}
	// Only their number, since a requirement can be a URL with credentials in it
	v.logStart(ctx, "pip install", "packages", len(v.cfg.Requirements))
	// An install that fails can leave the venv changed, so the marker no longer describes it
	_ = os.Remove(v.metaPath(requirementsMarker))
	// pip reads the requirements from what becomes the marker once they are installed
	pending := v.metaPath("requirements.txt")
	if err := os.WriteFile(pending, []byte(want), 0o644); err != nil {
		return err
	}
	// Not bin/pip, a script with the absolute path of the venv that it was made in, which in a copy of that venv
	// is the wrong one. -I keeps python from importing modules from the current directory.
	if err := v.run(ctx, pythonPath(v.venvDir()), "-I", "-m", "pip", "install", "-r", pending); err != nil {
		return err
	}
	_ = os.Rename(pending, v.metaPath(requirementsMarker))
	return nil
}

// logStart logs a step of Start. It doesn't wait for the Logger past the end of ctx, so that a Logger may call
// Close, which ends the ctx and then waits for Start to return.
func (v *Venv) logStart(ctx context.Context, msg string, kv ...any) {
	logged := make(chan struct{})
	go func() {
		defer close(logged)
		v.logInfo(ctx, msg, kv...)
	}()
	waitDone(ctx, nil, logged)
}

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
	w := v.worker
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

	err = w.out.push(frame)
	if err != nil {
		v.forget(callID)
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
	_, err := v.wait(ctx, nil, callID, result)
	return err
}

// wait blocks until the call completes, window delivers, or ctx ends. If the call completed, it consumes the
// result, even if another of these happened as well. Otherwise it returns false and ctx.Err(), which is nil if
// it was the window that ended.
func (v *Venv) wait(ctx context.Context, window <-chan time.Time, callID string, result any) (done bool, err error) {
	entry, err := v.lookup(callID)
	if err != nil {
		return false, err
	}
	if !waitDone(ctx, window, entry.done) {
		return false, ctx.Err()
	}
	return true, v.consume(callID, entry, result)
}

// waitDone blocks until done is closed, window delivers, or ctx ends, and reports whether done is closed, even if
// another of these happened as well.
func waitDone(ctx context.Context, window <-chan time.Time, done <-chan struct{}) bool {
	select {
	case <-done:
	case <-window:
	case <-ctx.Done():
	}
	select {
	case <-done:
		return true
	default:
		return false
	}
}

// lookup returns the entry of a call. Without one, the error is [ErrClosed] after Close, which drops them
// all, and [ErrUnknown] otherwise.
func (v *Venv) lookup(callID string) (*callEntry, error) {
	v.pendingMu.Lock()
	defer v.pendingMu.Unlock()
	entry, ok := v.calls[callID]
	if !ok {
		return nil, v.unknownErr()
	}
	return entry, nil
}

func (v *Venv) unknownErr() error {
	if v.closed.Load() {
		return ErrClosed
	}
	return ErrUnknown
}

func (v *Venv) forget(callID string) {
	v.pendingMu.Lock()
	defer v.pendingMu.Unlock()
	delete(v.calls, callID)
}

// Result is the non-blocking sibling of [Venv.Await]. If a terminal result is available it is
// consumed and unmarshaled into *result (or returned via err when Python raised). If the call
// is still running, returns ready=false, err=nil without consuming. If callID is unknown,
// returns ready=false, err=[ErrUnknown].
//
// As with Await, a successful delivery (ready=true) consumes the entry; subsequent Result or
// Await on the same callID returns [ErrUnknown].
func (v *Venv) Result(ctx context.Context, callID string, result any) (ready bool, err error) {
	entry, err := v.lookup(callID)
	if err != nil {
		return false, err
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
	var window <-chan time.Time
	if deadline, ok := ctx.Deadline(); ok {
		window = time.After(time.Duration(float64(time.Until(deadline)) * pollBudgetFraction))
	}
	return v.wait(ctx, window, callID, result)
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
		v.forget(callID) // unless ctx ended, Await already did
	}
	return err
}

// consume removes the entry from the calls map and translates its result into an Await/Result return value.
// Check and delete are atomic, so of two concurrent Awaits on the same callID exactly one gets the result;
// the other sees the entry gone and returns [ErrUnknown].
func (v *Venv) consume(callID string, entry *callEntry, result any) error {
	v.pendingMu.Lock()
	_, stillThere := v.calls[callID]
	delete(v.calls, callID)
	v.pendingMu.Unlock()
	if !stillThere {
		return v.unknownErr()
	}

	res := entry.result
	if res.err != nil {
		return res.err
	}
	if result == nil {
		return nil
	}
	value, err := res.value, res.valueErr
	if err == nil {
		value, err = normalizeFloats(value)
	}
	if err != nil {
		return fmt.Errorf("python call %s returned an invalid result: %w", entry.funcName, err)
	}
	return json.Unmarshal(value, result, jsonv1.FormatDurationAsNano(true))
}

// completeCall is invoked by the dispatch goroutine when a call_done frame arrives. It stores
// the terminal result on the entry and signals waiters by closing done. The entry is not
// removed here; consumption happens in [Venv.Await] / [Venv.Result] so that a caller that
// hasn't reached its Await yet can still observe the result, and TTL eviction has visibility
// to age out orphan results.
func (v *Venv) completeCall(frame *inboundFrame) {
	v.pendingMu.Lock()
	defer v.pendingMu.Unlock()
	entry, ok := v.calls[frame.CallID]
	if !ok {
		return
	}
	res := callResult{value: frame.Result, valueErr: frame.decodeErr}
	if !frame.OK {
		res.err = fmt.Errorf("python call %s failed: %s: %s", entry.funcName, frame.ErrorType, frame.ErrorMessage)
	}
	entry.complete(res)
}

// cleanupLoop is the background TTL evictor. It scans completed-but-not-consumed entries
// once per ttl/2 (so an entry's worst-case lingering time is ttl + ttl/2) and drops any
// whose completedAt + ttl is in the past. Stops on [Venv.Close].
func (v *Venv) cleanupLoop(ttl time.Duration) {
	t := time.NewTicker(max(ttl/2, time.Second))
	defer t.Stop()
	for {
		select {
		case <-v.closing.Done():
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

// TailStdOut returns the most recent stdout from the worker, up to 2 * OutputBufferKB KB.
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
// Results that were not claimed are dropped. Subprocesses that Python code started are not killed.
//
// Idempotent. A Close while another is in progress waits for it to finish, or returns ctx.Err() if ctx
// ends first.
func (v *Venv) Close(ctx context.Context) error {
	if !v.closed.CompareAndSwap(false, true) {
		if waitDone(ctx, nil, v.closeDone) {
			return nil
		}
		return ctx.Err()
	}
	defer close(v.closeDone)
	// Interrupt a Start in progress and wait for it to return, so that it can't go on to spawn a worker
	// or to write to BaseDir after they are cleaned up here. A Start from now on returns ErrClosed.
	v.cancelClosing()
	v.startLock <- struct{}{}
	defer func() { <-v.startLock }()

	v.mu.Lock()
	v.state = stateClosed
	w, stdoutRW, stderrRW := v.worker, v.stdoutRW, v.stderrRW
	v.worker, v.stdoutRW, v.stderrRW = nil, nil, nil
	lock := v.lock
	v.lock = nil
	v.mu.Unlock()

	if w != nil {
		w.out.close(ErrClosed)
		w.kill()
	}
	if stdoutRW != nil {
		_ = stdoutRW.Close()
		_ = stderrRW.Close()
	}

	// Wake parked Awaits, and let go of every entry, since a caller may hold on to a closed Venv. An Await
	// that wakes, or that comes later, finds no entry and returns ErrClosed.
	v.pendingMu.Lock()
	for _, entry := range v.calls {
		entry.complete(callResult{err: ErrClosed})
	}
	v.calls = map[string]*callEntry{}
	v.pendingMu.Unlock()

	// A worker that is still exiting could write to BaseDir while it is removed
	if w != nil {
		select {
		case <-w.exited:
		case <-ctx.Done():
		}
	}
	if v.ownsBaseDir {
		_ = os.RemoveAll(v.cfg.BaseDir)
	}
	_ = lock.Close() // harmless if nil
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

func venvBinaryExists(venvDir string) bool {
	_, err := os.Stat(pythonPath(venvDir))
	return err == nil
}

func randID() string {
	var buf [16]byte
	_, _ = rand.Read(buf[:])
	return hex.EncodeToString(buf[:])
}
