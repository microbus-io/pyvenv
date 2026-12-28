# pyvenv

Runs a Python virtual environment as an in-process worker for a Go program. The Go side spawns
one long-lived Python subprocess per `Venv`, talks to it over length-prefixed JSON frames over
pipes, and exposes typed `Call` into named Python functions.

The [README](README.md) covers how to use the package. This file captures *why* it is shaped
the way it is. The big design choices and the gotchas a future maintainer will hit.

## Commit messages

Do not add a `Co-Authored-By` trailer, or any other co-author attribution, to commit messages.

## Design Rationale

### Why a Go package, not a long-running RPC service

An obvious alternative shape was a standalone process that hosts venvs and serves them over
RPC (gRPC, HTTP, NATS) to many client programs. That shape carries real cost — a separate
deployment artifact, IDs that flow over the wire, cross-instance forwarding when a request
lands on the wrong host, capacity-aware allocation, idle eviction, heartbeats, and a result
store keyed by call ID.

In practice, the relationship between a Go program and its Python venv is 1:1. The Go program
already owns a process, a config, a lifecycle; the venv is just compute it needs to call into.
Bus indirection buys nothing the canonical pattern uses — it just adds latency and operational
surface.

Collapsing the bridge into an in-process Go package strips out everything that existed to
serve the multi-process case: no IDs, no forwarding, no allocation pool, no idle eviction.
The Go program owns its Python subprocess the same way it owns its SQL connection. Faster
(local pipe, no network round-trip per call), simpler (`Call(ctx, fn, args)` returns a
callID; `Await(ctx, callID, &out)` blocks for the result), and the operational surface drops
from a service-with-its-own-replicas to a library import.

The cost we accept: zero cross-program venv sharing. Two Go programs using `sentence-
transformers` each pip-install it into their own venv. Caching that across programs is an
orchestration concern (shared volume, pre-built image) and explicitly out of scope.

### Why JSON frames over pipes

The wire is length-prefixed JSON over a pair of pipes: 4-byte big-endian length, then a JSON body.
The Python side mirrors the same encoding (see `worker.py`'s `write_frame`/`read_frame`).

The pipes are file descriptors 3 and 4 of the worker (`cmd.ExtraFiles`), not its stdin and stdout.
Frames went over those at first, and `worker.py` moved them out of the way of Python code as it
started, but that was too late: a `sitecustomize` or a `.pth` file runs earlier, and what it prints
would be read as a frame.

Alternatives considered: Unix sockets, gRPC, shared memory.

- **Unix sockets**: portable enough, but require coordinating socket paths, cleanup on
  unexpected termination, permissions, and an extra connection handshake. A pipe gives
  the same byte stream guarantees without any path or lifecycle to manage.
- **gRPC**: adds a non-trivial Python and Go dependency for a one-process-deep RPC. Overkill
  for "call this function and wait."
- **Shared memory**: fastest, but the framing problem just moves — you still need an
  IPC-grade ring buffer or queue, plus all the cleanup-on-crash machinery that the kernel
  hands you for free with pipes.

A pair of pipes is the cheapest correct choice. The kernel cleans up pipes when either side dies.
No paths, no permissions, no extra deps. JSON keeps the protocol introspectable — `cat`-ing
the bytes between Go and Python during debugging is human-readable.

### Why worker.py is embedded, not pip-installed

`worker.py` is bundled into the Go binary via `//go:embed worker.py`. Start writes it to disk
at `BaseDir/meta/worker.py` and runs it. The alternative — installing a `pyvenv-worker`
package via pip — would couple the Python-side script to the published version of a separate
PyPI artifact, which would have to be kept in sync with the Go module.

Embedding means the Go binary and the worker that runs in the venv are atomically the same
version. Bumping the Go module bumps both halves of the protocol. No semver coordination, no
"pip install failed because the worker package wasn't on the mirror" failure mode.

The size cost is under 10 KB embedded; negligible.

### Why `Start` is serialized via a lock

`startLock` wraps the entire `Start` method. A concurrent second `Start` blocks until the first
returns, then observes `stateReady` and returns immediately.

The channels that signal progress belong to one `worker`, a struct that is made anew for each
subprocess, and never to the `Venv`. An earlier design kept them on the `Venv` and had to reset them
for each Start, and a frame or an exit of a prior worker could be taken for one of its replacement.

A `Start` that spawned a worker has one exchange with it: it sends the sources in a `define` frame,
even when there are none, and waits for the `ready` frame that tells whether they loaded.

The cost: a goroutine calling `Start` while another is mid-`Start` blocks until the first
finishes. That's the right behavior — there's no useful work for two concurrent Start calls
to do anyway. The wait ends with the second caller's own ctx, which is why the lock is a channel of
capacity 1 and not a `sync.Mutex`.

`Close` takes `startLock` too, after canceling the ctx of a Start in progress. Without it, Close
could tear down the rings and `BaseDir` under a running Start, which would then spawn a worker
that nothing owns.

### LivenessCallback is asymmetric on purpose

The callback fires for two async transitions only: `StateReady` (after a successful Start)
and `StateDied` (when the subprocess exits without a `Close`). It does **not** fire when:

- `Start` returns an error before reaching ready. The caller already received the error
  synchronously; no value in re-delivering it via callback.
- `Close` terminates the subprocess. The caller initiated it; no surprise to report.

The rule is enforced in `waitLoop`: it checks `state != stateReady` before firing `StateDied`,
and that the worker that exited is still the current one, not one that a retry has replaced.
A subprocess that dies during Start (e.g. ctx timeout before the ready frame arrives) is
treated as a Start failure, not as an unexpected death. `Start` watches the subprocess's exit
(`worker.exited`) alongside the frame it waits for, so it returns an error that wraps `ErrDied` at
once, rather than when its ctx ends. Whichever path runs first — Start
returning an error, or waitLoop observing the exit — wins; the other path sees a non-Ready
state and stays quiet.

Transitions are queued under `mu`, along with the state change, and delivered by one goroutine at a
time. With a goroutine for each, `StateDied` could overtake `StateReady`, and a consumer would end
up believing that a dead worker is ready.

This keeps the contract clean: "if you got `StateReady`, you may later get `StateDied`. If
you didn't, you won't." The microservice consuming this callback can write a simple
sub-activation / recovery loop without bookkeeping for the never-ready case.

### The pip-install marker is a literal string, not a hash

Start writes `BaseDir/meta/.requirements` containing `strings.Join(Requirements, "\n")`.
Subsequent Starts compare current Requirements against this file; if unchanged, pip install
is skipped. The marker is removed before the venv is created and before each pip install, so it
never outlives the packages it lists.

pip reads the requirements from `BaseDir/meta/requirements.txt`, which is renamed to the marker once
they are installed. Passing them as arguments would be a different syntax: a file can have comments,
for one.

A SHA256 (or any hash) would work too, but adds nothing — pip cares about the order of
requirements, so any reorder is a "real" change. The literal joined string is
identical-on-the-byte-for-byte basis to "what we'd hand pip," and it's debuggable: `cat
.requirements` shows you exactly what's installed.

Hash would also obscure the diagnostic: an operator looking at the marker can read the
package list directly.

The text doesn't tell whether a file that a `-r` or `-c` line names has changed, or the value of a
`${VAR}`, so with either of those pip runs on each Start. When nothing changed it has nothing to do.

### State machine, minus the state-op error sticky state

The states are `init` → `starting` → `ready`, with `died` as the async failure transition and
`closed` as the terminal state. The earlier `coreservices/venvpy` design had an extra
`state_error` that captured a failed PipInstall or Define and stayed sticky until the caller
explicitly retried or Deallocated.

This module collapses pip install and Define into Start. Either Start succeeds (transition
to `ready`) or it returns an error (state stays `init` so a subsequent Start can retry).
There's no separate "the prior state op failed and the venv is half-mutated" condition to
track because we don't expose Define as a separate operation. The caller can't end up in a
state where the worker is alive but the namespace is broken — Start either gets to ready or
it kills the worker on the way out.

### `Sources []string`, not `fs.FS`

The earlier `coreservices/venvpy` discovered Python sources by walking a directory and
applying a "service.py last, others alphabetical" convention. This module takes a flat
`[]string` of source bodies and runs them in slice order, in one namespace.

They are not joined into one body: each is compiled on its own, since `from __future__` must come
first in a file, and a traceback should tell which source a line is from. Their namespace is a real
module, `pyvenv_sources`, registered in `sys.modules`, because pickle looks classes up by module
name. It isn't named `__main__` so that `if __name__ == "__main__":` blocks don't run.

The convention belongs in the consumer, not the module. A microservice template can walk an
embed.FS and order however it wants — typically helpers first, then a main file last — but
that's a policy decision that varies per project. Embedding it in the module would force one
convention on every consumer.

The cost: callers do ~5 lines of file-reading boilerplate. Acceptable.

### The result stays as Python wrote it

`readFrames` decodes a frame into `inboundFrame`, whose `result` is a `jsontext.Value`, and the caller's
`Unmarshal` reads it into its own type. Nothing in between decodes it into `any`, so an integer beyond 2^53 reaches an
`int64` exactly. Do not decode the result into `map[string]any`, which would round it.

`normalizeFloats` walks the result's tokens and rewrites a number with a fraction or an exponent as Go writes a
`float64`, since `Unmarshal` refuses `3.0` for an integer and Python writes `6 / 2` as `3.0`. Integer literals pass
verbatim. A whole float below 2^64 is written with all of its digits, since the shortest form that round-trips to the
float, `1152921504606847000` for 2^60, is a different integer. `-0.0` becomes `-0`, which `Unmarshal` refuses for an
unsigned integer. Writing `0` instead would silently drop the sign for a caller that reads a float.

A Python dict such as `{1: "a", "1": "b"}` is written with a duplicate name. Allowing duplicates in the caller's
`Unmarshal` is not enough, since v2 merges the values of a repeated name when they are objects. `normalizeFloats`
therefore drops all but the last with `appendUniqueNames`, on a second pass that only such a result pays for.

The frame is decoded with `AllowInvalidUTF8` and `AllowDuplicateNames`, but its result is walked with invalid UTF-8
refused, so a lone surrogate, which Python's `json.dumps` writes as an escape, fails the call.

A frame must never be dropped silently, since its caller would wait until its ctx ends. One that fails to decode, such
as a result nested beyond the 10,000 levels that `jsontext` allows, is logged and dispatched with `decodeErr` set, which
fails the call. This relies on `worker.py` writing `result` last in the frame, after `callID` and `ok`.

The same goes for the other direction. Python refuses some JSON that Go writes, such as an integer of more than 4,300
digits, and `worker.py` then fails the call whose `callID` it finds at the start of the frame. This relies on the order
of the fields of `callFrame`.

### Errors from Python: type + message + traceback

Each `call_done` frame with `ok: false` carries `errorType` (the Python exception class
name), `errorMessage` (its `str()`), and `traceback` (the full formatted traceback). The Go
side surfaces `errorType` and `errorMessage` in the returned error string. The traceback is
written to the stderr ring buffer for diagnostics but not in the error string itself —
tracebacks are typically 10-20 lines of file paths that callers can't easily act on.

Programmatic discrimination ("was this a ValueError or a KeyError?") works via
`strings.Contains(err.Error(), "ValueError")`. Not type-safe, but matches the actual cross-
language interface — Python types don't map cleanly to Go types, so a string predicate is the
honest tool.

### Why the ring buffer is on-disk

`stdout` and `stderr` from the worker are piped through `ringWriter` to two files per stream
(`stdout-a`, `stdout-b`, etc.). `TailStdOut`/`TailStdErr` returns the contents of both files
concatenated.

An in-memory ring buffer would work too. The on-disk version costs nothing extra during
healthy operation (the OS keeps the recent writes in the page cache anyway), and survives an
in-process crash dump or a `kill -SEGV` to the Go program — the worker's last output is
sitting on disk for forensics. With an in-memory buffer the output dies with the process.

The cost: a few file handles per Venv. Trivial.

### Concurrent Call safety

`Call` is safe from multiple goroutines. The serialization points:

- **`pendingMu`** guards the `calls` map and the outcome of each entry, which
  `callEntry.complete` sets once. Insertion (before write) and deletion (when claimed) happen under the lock.
- **`frameQueue`** holds the frames on their way to one worker, and a single goroutine writes them, so
  frames never interleave on the wire. `Call` must not write to the pipe itself: the worker can't
  read while Python code holds the GIL, so once the pipe is full a write blocks, whatever the
  caller's ctx. The queue is unbounded, as is the executor's queue in Python that it feeds. It is
  closed before the pending calls are failed, by `waitLoop` and by `Close`, so a concurrent `Call`
  either has its entry failed with the others or gets the error from `push`.
- **`mu`** guards the state field and the current `worker` and the rings (`stdoutRW`,
  `stderrRW`).

The Python side serves the parallelism via `ThreadPoolExecutor(max_workers=N)`. Caller-side
Calls dispatch to the executor and return via the `call_done` frame's callID — no
serialization in Python beyond what the user's function itself imposes.

### Zero external dependencies

The package imports only the standard library. (`go.mod` lists `copyrighter`, a build tool that no code
imports.) This is a deliberate constraint:

- The module is consumable from any Go project without dragging in a transitive web.
- Vendoring is trivial.
- An auditor can read the dependency closure in one minute.

The `Logger` interface is defined inside this module rather than imported from any
framework's logging package, precisely to keep the module dependency-free. Consumers wrap
whatever sink they have (slog, log, a framework's own logger) with a small adapter.

### No `Cancel(callID)`

There is no way to interrupt a running Python call:

- Running threads cannot be safely interrupted from outside Python. No portable mechanism
  reaches inside native calls (PyTorch, NumPy hold the GIL until they return), and
  `PyThreadState_SetAsyncExc` is async-unsafe.
- We could `kill -9` the worker, but that loses every other in-flight call too and forces
  a venv rebuild. Not worth it without a concrete use case.

Callers that genuinely need mid-call cancellation should write their Python function to
accept a cooperative cancellation token (a value in `args` they check between safe points).
The module provides no built-in token.

### `Poll` is its own method, not a shorter `Await`

A workflow task has a deadline, and if the Python call outlives it the task must return in time to arm a retry
that rejoins the call. `Await` cannot serve that: it waits until ctx ends, so it returns at the very deadline the
task needed to beat, and with `ctx.Err()`, which a caller has to tell apart from a real failure. Making `Await`
return early would break the synchronous callers (`CallAndAwait` inside a single request), which want the whole
budget and read a deadline as a failure.

`Poll` waits for 4/5 of the time left until ctx's deadline and reports a still-running call as `(false, nil)`,
never as an error. The fraction matches the foreman's `Poll` in Microbus, which bridges an open-ended flow to a
bounded request the same way. A completed call is checked before anything else, so a result that is already in is
delivered even when ctx has no time left.

## Things that would surprise future-me

- **`BaseDir` defaults to a `MkdirTemp` directory created by `New`**, not by `Start`. The
  default temp dir is created eagerly so `Close` always has something to clean up. A caller
  that wants persistent venvs (e.g. for fast reuse across program restarts) must set
  `BaseDir` explicitly. `Close` removes only the default temp dir, never a `BaseDir` that the
  caller set.

- **`BaseDir` is locked from `Start` to `Close`** with `flock`, which the kernel releases if the
  process dies. The lock is on the directory itself: a lock file could be deleted, and the next Venv
  would then lock a new one. Two Venvs in one directory would create the venv over each other, run pip
  concurrently and truncate each other's output. On a file system without locks, such as some NFS
  mounts, there is no such protection and Start doesn't complain.

- **`venv` binary existence check skips bootstrap.** Start checks `BaseDir/venv/bin/python`
  and skips `python3 -m venv` if it exists. That binary appears before pip does, so its presence
  doesn't prove that the venv is complete: `BaseDir/meta/.creating` exists while the venv is being
  created, and a Start that finds it creates the venv again with `--clear`. The marker flags an
  interrupted creation rather than a finished one so that a venv that was built by other means,
  such as in a container image, is used as is and never cleared.

- **venv creation and pip run in a process group of their own.** Both start subprocesses, which hold
  the output pipes, so killing only the direct child would leave `Start` waiting for them past the
  end of its ctx. The flip side is that a Ctrl-C in the terminal doesn't reach them: they stop when
  `Start`'s ctx ends, or run to completion if the Go program is gone.

- **`Call` ignores `result` if it's nil.** A caller that doesn't need the return value (e.g.
  a Python function that mutates global state) passes `nil` and avoids the json.Unmarshal.

- **Python prints + module side effects go to the ring buffer, not the Go logger.** Print
  statements in a user's Python function land in `stdout-a`/`stdout-b`, as does the output of native
  code or a subprocess. Operational logging on the Python side should write to stderr (also captured
  in the ring), or return data in the call result and let Go log it.

- **Python code can't read stdin.** It is `/dev/null`, so `input()` raises `EOFError` and a
  subprocess that inherits stdin sees EOF.

- **`worker.py` must have no side effects on import.** A process that `multiprocessing` spawns
  imports it again, without the frame pipes, so whatever touches the process belongs in `main`.

- **The worker's output pipes are made with `os.Pipe`, not `cmd.StdoutPipe`.** `cmd.Wait` closes
  the latter as soon as the process exits, which lost a result that the worker had written but the
  frame reader hadn't read. `waitLoop` lets the readers reach EOF before it declares the worker dead,
  for at most `drainTimeout`, since a subprocess that outlives the worker can hold the pipes open.
  It waits a fraction of that for a worker that the Go side killed.

- **The worker ends with `os._exit`, so `atexit` handlers don't run.** `Close` kills the
  worker, so they can't be relied on in any case. The worker calls `os._exit` when its
  frames end, which is how it learns that the Go program is gone. A normal exit joins the executor's
  threads, so a call that never ends would keep an orphaned worker running forever. A thread of its
  own reads the frames, so that the worker notices even while the sources are loading. They load on the
  main thread, not the other way around, since some imports only work there. The thread needs the
  GIL to act on their end, so native code that holds the GIL keeps an orphaned worker alive
  until it returns. Nothing in portable Python gets around that: it takes a C signal handler or
  Linux's `PR_SET_PDEATHSIG`, which fires when the parent's *thread* exits and so misfires under Go.

- **`Start` does not pre-warm the worker for tests.** Each test that spins up a `Venv` pays
  the full bootstrap cost (`python3 -m venv` is ~1s on a fast Mac, slower on Linux). Tests
  that don't need a real venv use the unit-test entry points (`TestNew_*`, `TestCall_NotReady`,
  etc.) which never call `Start`.

- **Windows is not supported.** The worker's output pipe is passed with `cmd.ExtraFiles`, which
  Windows lacks, and the paths assume `venv/bin`. The package still compiles there
  (`proc_other.go`), so that a program that only imports it can be built.

- **`requirePython3` skips, doesn't fail.** Tests that need a real Python skip when `python3 -m
  venv --help` fails, so the suite stays green on minimal CI images without `python3-venv`.
  The CI workflow runs the same check as a step of its own, so there a missing `venv` fails the
  job. Locally, `go test -v ./...` shows whether the integration tests are PASS or SKIP.

- **`Logger` uses `LogInfo` / `LogError` rather than slog-style `Info` / `Error`.** The
  `Log`-prefixed names match a common framework convention (so a structured-logger value from
  such a framework can be passed directly without an adapter). Consumers using slog directly
  wrap it in a small adapter; the surface is two methods.
