# pyvenv

[![License Apache 2](https://img.shields.io/badge/License-Apache2-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Go](https://img.shields.io/badge/Go-1.27.3+-00ADD8?logo=go&logoColor=white)](https://go.dev/)
[![Reference](https://pkg.go.dev/badge/github.com/microbus-io/pyvenv)](https://pkg.go.dev/github.com/microbus-io/pyvenv)
[![Test](https://github.com/microbus-io/pyvenv/actions/workflows/test.yaml/badge.svg?branch=main&event=push)](https://github.com/microbus-io/pyvenv/actions/workflows/test.yaml)
[![Vulnerabilities](https://github.com/microbus-io/pyvenv/actions/workflows/vulncheck.yaml/badge.svg?branch=main&event=push)](https://github.com/microbus-io/pyvenv/actions/workflows/vulncheck.yaml)
[![Discord](https://img.shields.io/badge/Discord-Join-5865F2?logo=discord&logoColor=white)](https://discord.gg/FAJHnGkNqJ)

Run a Python virtual environment as an in-process worker for a Go program.

`pyvenv` spawns one long-lived Python subprocess per `Venv`, talks to it over
length-prefixed JSON frames over pipes, and exposes typed `Call`/`Await`
into named Python functions. The Go side stays in charge of all concerns
(logging, tracing, retries, downstream calls); Python is a pure compute
kernel. `Call` returns immediately with a `callID`; `Await(ctx, callID)`
blocks until the call completes. A ctx-expired `Await` does not consume the
in-flight call — a later `Await` on the same `callID` re-enters the wait, so
Python work can outlive any single caller's ctx (e.g. a workflow task's
per-step time budget).

The package is framework-agnostic: its only dependency is the Go standard
library. The intended consumer is any Go program that wants to call into
Python libraries (PyTorch, pandas, scikit-learn, sentence-transformers, etc.)
without reimplementing subprocess management.

## Install

```sh
go get github.com/microbus-io/pyvenv
```

Requires Go 1.27.3, and `python3` (and the standard library `venv` module) on the host's
PATH at runtime, or an explicit `PythonInterpreter` config value.

Runs on Unix systems, such as Linux and macOS. The package compiles on Windows, but `Start` fails there.

## Usage

```go
package main

import (
    "context"
    "embed"
    "fmt"

    "github.com/microbus-io/pyvenv"
)

//go:embed *.py
var pyFiles embed.FS

func main() {
    ctx := context.Background()

    helpers, _ := pyFiles.ReadFile("helpers.py")
    service, _ := pyFiles.ReadFile("service.py")

    v, err := pyvenv.New(pyvenv.Config{
        Sources:      []string{string(helpers), string(service)},
        Requirements: []string{"sentence-transformers"},
        MaxWorkers:   2,
    })
    if err != nil {
        panic(err)
    }
    defer v.Close(ctx)

    if err := v.Start(ctx); err != nil {
        panic(err)
    }

    var out struct {
        Vector []float64 `json:"vector"`
    }
    // Synchronous convenience: Call + Await on the same goroutine.
    err = v.CallAndAwait(ctx, "embed", map[string]any{"text": "hello world"}, &out)
    if err != nil {
        panic(err)
    }
    fmt.Println(out.Vector)

    // Or split for callers that need to outlive their ctx (e.g. workflow tasks):
    callID, _ := v.Call(ctx, "embed", map[string]any{"text": "another"})
    // ... store callID somewhere durable, then wait for most of ctx's remaining time ...
    done, _ := v.Poll(ctx, callID, &out)
    if !done {
        // ... still running: return early and Poll the same callID again later ...
    }
}
```

A matching `service.py`:

```python
from sentence_transformers import SentenceTransformer

MODEL = SentenceTransformer("all-MiniLM-L6-v2")

def embed(args):
    vec = MODEL.encode(args["text"]).tolist()
    return {"vector": vec}
```

`Sources` run in order in one namespace, so a later source can use the names of an earlier one without importing it.
Each is compiled on its own: it can have its own `from __future__` imports, and a traceback names it by its index, such
as `<Sources[1]>`. The namespace is that of a module named `pyvenv_sources`, so `if __name__ == "__main__":` blocks
don't run, and classes that the sources define can be pickled. Only the worker has that module: another process, such as
one that `multiprocessing` spawns, can't unpickle them.

## Lifecycle

| Phase | What happens |
|---|---|
| `New` | Validate config; no subprocess yet. |
| `Start` | Create a venv in a directory of its own via `python3 -m venv`. Run `pip install` if there are `Requirements`. Spawn `worker.py` under the venv's Python. Send it the `Sources` in one `define` frame, and block until it has loaded them and replies with its `ready` frame. |
| `Call` | Marshal `args` to JSON, send a `call` frame, return a `callID`. Does not block on Python execution. |
| `Await` | Block until the call identified by `callID` completes or ctx expires. On success, unmarshal the result and consume the entry — subsequent Awaits on the same callID return `ErrUnknown`. On ctx expiry, do not consume. |
| `Poll` | Wait for most of ctx's remaining time, then report. Returns `(true, nil)` on success with the result populated, `(true, <python error>)` on Python failure, and `(false, nil)` if the call is still running when the window ends, without consuming it. A ctx with no deadline is waited on in full. Use it when a deadline-bounded caller must hand the wait on, such as a workflow task that retries. |
| `Result` | Non-blocking peek. Returns `(false, nil)` while the call is in flight, `(true, nil)` on success with the result populated, `(true, <python error>)` on Python failure, `(false, ErrUnknown)` when the callID is unknown. |
| `CallAndAwait` | Convenience: `Call` followed by `Await` on the same goroutine. Synchronous shape. If ctx ends first, the result is discarded. |
| `Close` | Kill the subprocess, wake parked Awaits and interrupt a `Start` in progress, all with `ErrClosed`. Drop unclaimed results. Subprocesses that Python code started are not killed. Remove the venv on disk. Idempotent. |

The worker ignores SIGINT and SIGTERM, so that a Go program that receives them can finish its calls in progress before
it calls `Close`.

`Start` is safe to call again after `StateDied` or an error. It skips the steps that already succeeded, so the venv and its packages are reused, and spawns a fresh worker.

## Liveness

```go
v, _ := pyvenv.New(pyvenv.Config{
    // ...
    LivenessCallback: func(state pyvenv.State, err error) {
        switch state {
        case pyvenv.StateReady:
            // Worker is up. Activate dependent features.
        case pyvenv.StateDied:
            // Subprocess crashed. Recover (e.g. v.Start(ctx) again).
        }
    },
})
```

`LivenessCallback` fires only on async transitions:

- `StateReady` after a successful `Start`.
- `StateDied` when the subprocess exits unexpectedly (not when `Close` killed it).

Transitions are delivered one at a time, in the order they happened. The callback may call `Start` or `Close`.

`Start` failures surface as the synchronous error from `Start` — no callback for the never-ready case.

## Wire protocol

`pyvenv` and `worker.py` exchange length-prefixed JSON frames. A 4-byte
big-endian unsigned length prefixes each JSON body.

Go → Python:

```json
{"type": "define", "sources": ["<python source>", ...]}
{"type": "call",   "callID": "<id>", "func": "<name>", "args": <any JSON>}
```

Python → Go:

```json
{"type": "ready",     "ok": true}
{"type": "ready",     "ok": false, "errorType": "...", "errorMessage": "...", "traceback": "..."}
{"type": "call_done", "callID": "<id>", "ok": true,  "result": <any JSON>}
{"type": "call_done", "callID": "<id>", "ok": false, "errorType": "...", "errorMessage": "...", "traceback": "..."}
```

Frames are exchanged over a pair of pipes, file descriptors 3 and 4 of `worker.py`. Output that Python code writes to stdout or stderr is captured into per-stream ring buffers accessible via `TailStdOut` and `TailStdErr`. Python code that reads stdin sees end-of-file.

JSON has no representation for `NaN` or `Infinity`, so a Python function that returns one fails the call with a
`ValueError`. Convert such values to `None` to receive them as JSON `null`.

Of the types that JSON doesn't have, dates, times, `Decimal`, `UUID` and `pathlib` paths are converted with `str()`.
Any other, such as a set, `bytes`, a NumPy array or scalar, a generator or the coroutine of an `async` function, fails
the call with a `TypeError`. Convert it in the Python function, such as with `.tolist()`.

The arguments and the result are encoded with `encoding/json/v2`:

- The names in a result match the `json` tags of the Go type exactly, case included.
- A nil slice or map in the arguments reaches Python as an empty list or dict, not `None`.
- Use `omitzero`, not `omitempty`, to leave a zero argument out, so that `args.get("n", default)` sees the default in
  Python. `omitempty` leaves out only a value that encodes as `null`, `""`, `[]` or `{}`, so a `0` or `false` is still
  sent.
- A byte array, such as `[4]byte`, reaches Python as a base64 string, as a `[]byte` does.
- A string in the arguments that is not valid UTF-8 fails `Call` with an error.
- A `time.Duration` is an integer of nanoseconds, both ways.
- Integers are exact at any size that the Go type holds. A whole float, such as `6 / 2`, which Python writes as `3.0`,
  can be read into a Go integer. The exception is `-0.0`, which keeps its sign and so can't be read into an unsigned one.
- Arguments that Python refuses to decode fail the call. By default these include integers of more than 4,300 digits and
  very deep nesting.
- When two keys of a dict have the same JSON name, such as `1` and `"1"`, the last one wins.
- A result that is not valid JSON, such as one with a string that holds a lone surrogate, or that is nested more
  than about 10,000 levels deep, fails the call with an error.
  A caller that passes a nil result is not failed by it.

## Result cache

A completed call's result is held in an in-memory cache keyed by `callID`
until either a successful `Await` / `Result` consumes it, or `Config.ResultCacheTTL`
elapses (default 15 minutes; set negative to disable eviction). A consumed
result frees the entry immediately; the TTL is the safety net for callers
that never come back to claim their result. Results survive the death of the
worker and a new `Start`; a call that the death interrupted returns `ErrDied`.

Single-delivery semantics: only one successful `Await` (or `Result`) per
`callID`. Concurrent waiters would have one win the delivery and the other
receive `ErrUnknown`. The framework-side workflow primitives don't normally
create concurrent Awaits — retries within a flow are sequential and Fork
creates a fresh task that issues its own `Call` — so this is a documented
library-level constraint rather than a workflow-author concern.

## Concurrency

One Python process holds one GIL, but the GIL is released during native
calls (PyTorch, NumPy, pandas) and during I/O. Concurrent `Call`s into the
same `Venv` run on threads in a `ThreadPoolExecutor` sized by
`Config.MaxWorkers`.

Two `Call`s with the same function name and different args run on separate
worker threads in parallel, assuming the Python code is thread-safe. The
caller is responsible for ensuring that.

For pure-Python CPU-bound work that won't release the GIL, the right answer
is one `Venv` per worker, not multiple workers within one `Venv`. Run
several `Venv` instances in your Go program if you need process-level
parallelism.

Each `Venv` has a private directory, which `Start` creates and `Close` removes,
so they don't interfere with each other. Set `Config.BaseDir` to choose where
those directories go, such as on a disk with more room than the system's temp
directory. A program that ends without `Close` leaves its directory behind.

## Output buffers

Each `Venv` has rolling stdout and stderr buffers in its directory on disk. `TailStdOut()` and `TailStdErr()` return up to
`2 * OutputBufferKB` KB of recent output. Pull-based: callers only pay
for output they actually fetch.

The traceback of a Python exception that fails a `Call` or `Start` is written to
the stderr buffer. The returned error has only the exception's type and message.

Output from concurrent `Call`s interleaves in the buffer. That is expected
— per-call tagging would require per-call buffers, which scales worse.

## License

Apache 2.0.
