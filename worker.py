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

# pyvenv worker. Reads length-prefixed JSON frames from a pipe, loads the
# sources of the `define` frame, runs each `call` frame on a
# ThreadPoolExecutor, and writes response frames to another pipe.

import argparse
import datetime
import decimal
import json
import linecache
import os
import pathlib
import queue
import re
import signal
import struct
import sys
import threading
import traceback
import types
import uuid
from concurrent.futures import ThreadPoolExecutor

# The sources run in a module of their own, one that can be imported, so that pickle finds the classes and
# functions that they define.
_module = types.ModuleType("pyvenv_sources")
sys.modules[_module.__name__] = _module
GLOBALS = _module.__dict__

# The pipes that carry the frames, on file descriptors that the Go side passes. They are opened by main, not here,
# since a process that multiprocessing spawns imports this file too, without those descriptors.
_frames_out = None
_frames_in = None
_frames_out_lock = threading.Lock()


def open_frames():
    global _frames_out, _frames_in
    for fd in (3, 4):
        os.set_inheritable(fd, False)  # a subprocess must not hold on to them
    _frames_out = os.fdopen(3, "wb")
    _frames_in = os.fdopen(4, "rb")


# Kept from any change that Python code makes to the json module
_dumps = json.dumps
_loads = json.loads


def _encode_other(obj):
    # Types that have an evident text form. Anything else, such as a coroutine that was not awaited or an array, would
    # turn into text that only looks like a result.
    if isinstance(obj, (datetime.date, datetime.time, decimal.Decimal, pathlib.PurePath, uuid.UUID)):
        return str(obj)
    raise TypeError("a value of type %s can't be returned as JSON" % type(obj).__name__)


def write_frame(obj):
    # NaN and Infinity are not valid JSON and the Go side would drop the frame, so raise instead.
    # Encoding can run Python code too, such as the __str__ of a result
    data = run_user_code(lambda: _dumps(obj, default=_encode_other, allow_nan=False)).encode("utf-8")
    with _frames_out_lock:
        _frames_out.write(struct.pack(">I", len(data)))
        _frames_out.write(data)
        _frames_out.flush()


def read_frame():
    # A read returns less than it was asked for only at the end of the stream
    header = _frames_in.read(4)
    if len(header) < 4:
        return None
    (n,) = struct.unpack(">I", header)
    body = _frames_in.read(n)
    return body if len(body) == n else None


# The start of a call frame, as the Go side writes it
_CALL_PREFIX = re.compile(rb'\{"type":"call","callID":"([0-9a-f]+)"')


def decode_frame(body):
    try:
        return _loads(body)
    except Exception as e:
        # Python refuses some valid JSON, such as an integer of thousands of digits or very deep nesting. Only
        # the call that sent it should fail.
        match = _CALL_PREFIX.match(body)
        if match is None:
            raise
        return {"type": "bad_call", "callID": match.group(1).decode("ascii"), "error": e}


def die():
    """Ends the worker because of the current exception, even if that can't be reported."""
    try:
        traceback.print_exc()
    finally:
        os._exit(1)


def read_loop(frames):
    # Runs on a thread of its own, so that the worker exits as soon as the Go program is gone, even while
    # the main thread is loading sources. A normal exit would wait for the running calls, which may never end.
    try:
        while True:
            body = read_frame()
            if body is None:
                os._exit(0)
            frames.put(decode_frame(body))
            del body  # not to hold on to a large one while waiting for the next
    except BaseException:
        die()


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


_pid = None  # of the worker, which tells it from a child that Python code forks


def run_user_code(func, *args):
    """Calls func, and doesn't return in a child that it forked.

    Such a child has a copy of what its parent is doing, but must not respond for it, so it ends here, with the exit
    status that it would have as a script.
    """
    try:
        result = func(*args)
    except BaseException as e:
        if os.getpid() == _pid:
            raise
        status = 1
        try:
            if isinstance(e, SystemExit):
                status = e.code if isinstance(e.code, int) else int(e.code is not None)
            else:
                traceback.print_exc()
        finally:  # whatever else goes wrong
            os._exit(status & 0xFF)
    if os.getpid() != _pid:
        os._exit(0)
    return result


def handle_define(sources):
    try:
        for i, code in enumerate(sources):
            # Compiled one by one, so that each can have its own `from __future__` imports and tracebacks
            # tell them apart. The cache entry gives tracebacks the text of the lines.
            filename = "<Sources[%d]>" % i
            linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
            run_user_code(exec, compile(code, filename, "exec", dont_inherit=True), GLOBALS)
        write_frame({"type": "ready", "ok": True})
    except BaseException as e:  # including SystemExit, which would end the worker
        write_frame({"type": "ready", "ok": False, **_err_payload(e)})


def fail_call(call_id, e):
    write_frame({"type": "call_done", "callID": call_id, "ok": False, **_err_payload(e)})


def run_call(call_id, func_name, args):
    try:
        func = GLOBALS.get(func_name)
        if func is None:
            raise NameError("function %r not defined" % func_name)
        result = run_user_code(func, args)
        # The result goes last, so that the Go side knows the callID if it can't decode the result.
        write_frame({"type": "call_done", "callID": call_id, "ok": True, "result": result})
    except BaseException as e:  # including SystemExit
        try:
            fail_call(call_id, e)
        except BaseException:
            # Without a response the caller would wait for good. The end of the worker fails its calls.
            die()


def restore_signals():
    # A child that Python code forks is to heed the signals that the worker doesn't
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-workers", type=int, default=1)
    opts = parser.parse_args()

    # A Ctrl-C in the terminal reaches every process of the Go program's group, and a supervisor such as systemd may
    # send SIGTERM to every process of a service. Whether to stop on them is up to the Go program, which may want to
    # finish its calls first; the worker exits when its frames end.
    # Not SIG_IGN, which the subprocesses of Python code would inherit.
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda signum, frame: None)
    os.register_at_fork(after_in_child=restore_signals)
    global _pid
    _pid = os.getpid()
    sys.stdout.reconfigure(line_buffering=True)
    open_frames()

    executor = ThreadPoolExecutor(max_workers=opts.max_workers)

    # The main thread handles the frames, so that the sources load on it: some libraries require that of
    # their import, such as to set a signal handler.
    frames = queue.SimpleQueue()
    threading.Thread(target=read_loop, args=(frames,), daemon=True).start()

    try:
        while True:
            frame = frames.get()
            t = frame.get("type")
            if t == "define":
                handle_define(frame.get("sources") or [])
            elif t == "call":
                executor.submit(run_call, frame.get("callID"), frame.get("func"), frame.get("args"))
            elif t == "bad_call":  # from decode_frame, not from the wire
                fail_call(frame["callID"], frame["error"])
            else:
                write_frame({
                    "type": "error",
                    "errorType": "ProtocolError",
                    "errorMessage": "unknown frame type %r" % t,
                })
            del frame  # not to hold on to large args while waiting for the next
    except BaseException:
        die()


if __name__ == "__main__":
    main()
