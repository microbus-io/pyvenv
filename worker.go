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
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strconv"
	"sync"
	"time"
)

// worker is one Python subprocess. Each Start that needs one spawns a new worker, so nothing here is ever
// reset, and a frame or an exit of a prior worker can't be taken for one of its replacement.
type worker struct {
	cmd    *exec.Cmd
	frames io.WriteCloser // its end tells the worker to exit
	out    *frameQueue    // frames on their way to the worker; closed when it exits
	loaded chan error     // receives the outcome of loading the sources; capacity 1
	exited chan struct{}  // closed once the worker has exited and its frames are dispatched

	exitErr error // wraps ErrDied; set before exited is closed

	killOnce sync.Once
	killed   chan struct{} // closed by kill
}

// drainTimeout bounds the wait for the worker's pipes to reach EOF after it exits. A subprocess that Python
// code started and that outlives the worker can hold them open.
const drainTimeout = 2 * time.Second

// spawnWorker starts a worker, along with the goroutines that serve it, and makes it the current one.
func (v *Venv) spawnWorker() (*worker, error) {
	script := v.metaPath("worker.py")
	if err := os.WriteFile(script, workerPySource, 0o644); err != nil {
		return nil, fmt.Errorf("write worker.py: %w", err)
	}
	cmd := exec.Command(pythonPath(v.venvDir()), script, "--max-workers", strconv.Itoa(v.cfg.MaxWorkers))

	// The worker's ends of the pipes are its stdout, its stderr, and file descriptors 3 and 4, on which it
	// writes and reads frames. Those are apart from stdout and stdin because Python code can use these before
	// worker.py gets to run. The pipes are not made by cmd because its Wait would close them, along with any
	// result that the worker wrote before it exited and that was not read yet.
	var ours, theirs [4]*os.File
	closeAll := func(files [4]*os.File) {
		for _, f := range files {
			_ = f.Close() // harmless if nil
		}
	}
	for i := range ours {
		var err error
		ours[i], theirs[i], err = os.Pipe()
		if err != nil {
			closeAll(ours)
			closeAll(theirs)
			return nil, err
		}
	}
	ours[3], theirs[3] = theirs[3], ours[3] // the one that the worker reads
	stdoutR, stderrR, framesR, framesW := ours[0], ours[1], ours[2], ours[3]
	cmd.Stdout, cmd.Stderr, cmd.ExtraFiles = theirs[0], theirs[1], theirs[2:]
	err := cmd.Start()
	closeAll(theirs) // the child holds its own copies; ours would keep the readers from reaching EOF
	if err != nil {
		closeAll(ours)
		return nil, fmt.Errorf("start worker: %w", err)
	}

	w := &worker{
		cmd:    cmd,
		frames: framesW,
		out:    newFrameQueue(),
		loaded: make(chan error, 1),
		exited: make(chan struct{}),
		killed: make(chan struct{}),
	}
	v.mu.Lock()
	v.worker = w
	stdoutRW, stderrRW := v.stdoutRW, v.stderrRW // captured because Close clears the fields
	v.mu.Unlock()

	var reading sync.WaitGroup
	reading.Go(func() { _, _ = io.Copy(stdoutRW, stdoutR) })
	reading.Go(func() { _, _ = io.Copy(stderrRW, stderrR) })
	reading.Go(func() { _ = readFrames(framesR, func(frame *inboundFrame) { v.dispatch(w, frame) }) })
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
		case <-w.killed:
			// No result is wanted anymore, only what the worker printed, and that is there already
			select {
			case <-drained:
			case <-time.After(drainTimeout / 20):
			}
		}
		closeAll(ours)
	}
	go v.waitLoop(w, drain)
	go func() {
		if err := w.out.writeTo(framesW); err != nil {
			// The worker is gone or going. waitLoop fails its calls.
			w.out.close(fmt.Errorf("%w: %v", ErrDied, err))
		}
	}()
	return w, nil
}

// load sends the sources to the worker and waits until it has loaded them and is ready for calls. It returns
// early if the worker exits.
func (w *worker) load(ctx context.Context, sources []string) error {
	frame, err := encodeFrame(map[string]any{"type": frameDefine, "sources": sources})
	if err != nil {
		return err
	}
	if err := w.out.push(frame); err != nil {
		return err
	}
	select {
	case err := <-w.loaded:
		return err
	case <-w.exited:
		return w.exitErr
	case <-ctx.Done():
		return ctx.Err()
	}
}

// kill ends the worker without waiting for it to exit.
func (w *worker) kill() {
	w.killOnce.Do(func() { close(w.killed) })
	_ = w.frames.Close()
	_ = w.cmd.Process.Kill()
}

// waitLoop waits for the worker to exit, and if it was in service, fails its calls and reports its death. A
// worker that exits before then fails Start instead.
func (v *Venv) waitLoop(w *worker, drain func()) {
	diedErr := ErrDied
	if waitErr := w.cmd.Wait(); waitErr != nil {
		diedErr = fmt.Errorf("%w: %v", ErrDied, waitErr)
	}
	drain()
	w.exitErr = diedErr
	close(w.exited)
	// Closed before the pending calls are failed below, so that a Call either is among them or gets an error.
	w.out.close(diedErr)

	v.mu.Lock()
	defer v.mu.Unlock()
	// A failed Start returns once the worker exited, so a retry can have replaced this one by now
	if v.state != stateReady || v.worker != w {
		return
	}
	v.state = stateDied
	// v.mu is held until the calls are failed, so that a Start that retries can't have calls of the new
	// worker among them. They stay in the map for their callers to find out.
	v.pendingMu.Lock()
	for _, entry := range v.calls {
		entry.complete(callResult{err: diedErr})
	}
	v.pendingMu.Unlock()
	v.fireLiveness(StateDied, diedErr)
}

// dispatch handles a frame that the worker sent.
func (v *Venv) dispatch(w *worker, frame *inboundFrame) {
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
		var err error
		if !frame.OK {
			err = fmt.Errorf("%s: %s", frame.ErrorType, frame.ErrorMessage)
		}
		select {
		case w.loaded <- err:
		default: // the worker sends only one
		}
	case frameCallDone:
		v.completeCall(frame)
	case frameError:
		v.logError(context.Background(), "worker reported error",
			"errorType", frame.ErrorType, "errorMessage", frame.ErrorMessage)
	}
}
