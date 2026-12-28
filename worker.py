# Copyright (c) 2026 Microbus LLC and various contributors
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
# 	http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pyvenv worker. Reads length-prefixed JSON frames on stdin, dispatches
# `define` and `call` frames to a ThreadPoolExecutor, writes response
# frames on stdout under a lock.

import argparse
import json
import linecache
import os
import queue
import re
import signal
import struct
import sys
import threading
import traceback
import types
from concurrent.futures import ThreadPoolExecutor

# A Ctrl-C in the terminal reaches every process of the Go program's group. Whether to stop on it is up to
# the Go program, which may want to finish its calls first; the worker exits when its stdin closes.
signal.signal(signal.SIGINT, signal.SIG_IGN)

# The sources run in a module of their own, one that can be imported, so that pickle finds the classes and
# functions that they define.
_module = types.ModuleType("pyvenv_sources")
sys.modules[_module.__name__] = _module
GLOBALS = _module.__dict__
_stdout_lock = threading.Lock()
# Frames go to a private duplicate of stdout. File descriptor 1 is then pointed at the pipe the Go
# side passes as file descriptor 3, so that prints, native code and subprocesses reach the stdout
# ring rather than the frame stream.
_stdout = os.fdopen(os.dup(1), "wb")
os.dup2(3, 1)
os.close(3)
sys.stdout.reconfigure(line_buffering=True)
# Likewise for stdin: frames are read from a private duplicate, and user code that reads file
# descriptor 0 sees EOF instead of swallowing frames.
_stdin = os.fdopen(os.dup(0), "rb")
_devnull = os.open(os.devnull, os.O_RDONLY)
os.dup2(_devnull, 0)
os.close(_devnull)


def write_frame(obj):
    # NaN and Infinity are not valid JSON and the Go side would drop the frame, so raise instead.
    data = json.dumps(obj, default=str, allow_nan=False).encode("utf-8")
    with _stdout_lock:
        _stdout.write(struct.pack(">I", len(data)))
        _stdout.write(data)
        _stdout.flush()


def read_frame():
    header = _stdin.read(4)
    if not header or len(header) < 4:
        return None
    (n,) = struct.unpack(">I", header)
    body = b""
    while len(body) < n:
        chunk = _stdin.read(n - len(body))
        if not chunk:
            return None
        body += chunk
    return body


# The start of a call frame, as the Go side writes it
_CALL_PREFIX = re.compile(rb'\{"type":"call","callID":"([0-9a-f]+)"')


def decode_frame(body):
    try:
        return json.loads(body)
    except Exception as e:
        # Python refuses some valid JSON, such as an integer of thousands of digits or very deep nesting. Only
        # the call that sent it should fail.
        match = _CALL_PREFIX.match(body)
        if match is None:
            raise
        return {"type": "bad_call", "callID": match.group(1).decode("ascii"), "error": e}


def read_loop(frames):
    # Runs on a thread of its own, so that the worker exits as soon as the Go program is gone, even while
    # the main thread is loading sources. A normal exit would wait for the running calls, which may never end.
    try:
        while True:
            body = read_frame()
            if body is None:
                os._exit(0)
            frames.put(decode_frame(body))
    except BaseException:
        traceback.print_exc()
        os._exit(1)


def _attempt(describe, fallback):
    try:
        return describe()
    except BaseException:
        return fallback


def _err_payload(e):
    # Each of these can run code of the exception's class. If that raises, the caller must still get a
    # response, and the thread that sends it must survive.
    return {
        "errorType": _attempt(lambda: type(e).__name__, "Exception"),
        "errorMessage": _attempt(lambda: str(e), "<exception str() failed>"),
        "traceback": _attempt(
            lambda: "".join(traceback.format_exception(type(e), e, e.__traceback__)),
            "<traceback unavailable>\n",
        ),
    }


def handle_define(op_id, sources):
    try:
        for i, code in enumerate(sources):
            # Compiled one by one, so that each can have its own `from __future__` imports and tracebacks
            # tell them apart. The cache entry gives tracebacks the text of the lines.
            filename = "<Sources[%d]>" % i
            linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
            exec(compile(code, filename, "exec", dont_inherit=True), GLOBALS)
        write_frame({"type": "op_done", "opID": op_id, "ok": True})
    except BaseException as e:  # including SystemExit, which would end the worker
        frame = {"type": "op_done", "opID": op_id, "ok": False}
        frame.update(_err_payload(e))
        write_frame(frame)


def _run_call(func_name, args):
    func = GLOBALS.get(func_name)
    if func is None:
        raise NameError("function %r not defined" % func_name)
    return func(args)


def fail_call(call_id, e):
    frame = {"type": "call_done", "callID": call_id, "ok": False}
    frame.update(_err_payload(e))
    write_frame(frame)


def handle_call(executor, call_id, func_name, args):
    def _done(future):
        try:
            result = future.result()
            # The result goes last, so that the Go side knows the callID if it can't decode the result.
            write_frame({
                "type": "call_done",
                "callID": call_id,
                "ok": True,
                "result": result,
            })
        except BaseException as e:  # including SystemExit, which would end this pool thread
            fail_call(call_id, e)

    future = executor.submit(_run_call, func_name, args)
    future.add_done_callback(_done)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-workers", type=int, default=1)
    opts = parser.parse_args()

    executor = ThreadPoolExecutor(max_workers=opts.max_workers)

    # The main thread handles the frames, so that the sources load on it: some libraries require that of
    # their import, such as to set a signal handler.
    frames = queue.SimpleQueue()
    threading.Thread(target=read_loop, args=(frames,), daemon=True).start()

    write_frame({"type": "ready"})

    try:
        while True:
            frame = frames.get()
            t = frame.get("type")
            if t == "define":
                handle_define(frame.get("opID"), frame.get("sources") or [])
            elif t == "call":
                handle_call(executor, frame.get("callID"), frame.get("func"), frame.get("args"))
            elif t == "bad_call":  # from decode_frame, not from the wire
                fail_call(frame["callID"], frame["error"])
            elif t == "ping":
                write_frame({"type": "pong"})
            else:
                write_frame({
                    "type": "error",
                    "errorType": "ProtocolError",
                    "errorMessage": "unknown frame type %r" % t,
                })
    except BaseException:
        traceback.print_exc()
        os._exit(1)


if __name__ == "__main__":
    main()
