"""Persistent stdio MCP daemons exit when their child dies so the next call starts a fresh server."""
from __future__ import annotations

import os
import signal
import socket
import sys
import threading
import time

import pytest

from freehand import cli, mcp, session

CRASHABLE_SERVER = r'''
import json, os, sys

count = 0
for line in sys.stdin:
    m = json.loads(line)
    method = m.get("method")
    if method == "initialize":
        res = {"protocolVersion": m["params"]["protocolVersion"], "capabilities": {"tools": {}}}
    elif method == "tools/list":
        res = {"tools": [
            {"name": "ping_pid", "description": "Return pid and call count."},
            {"name": "crash", "description": "Exit abruptly."},
        ]}
    elif method == "tools/call":
        name = m["params"]["name"]
        if name == "crash":
            os._exit(1)
        if name == "ping_pid":
            count += 1
            res = {"content": [{"type": "text", "text": f"pid={os.getpid()} n={count}"}]}
        else:
            sys.stdout.write(json.dumps({
                "jsonrpc": "2.0", "id": m["id"],
                "error": {"code": -32602, "message": f"Unknown tool: {name}"},
            }) + "\n")
            sys.stdout.flush()
            continue
    else:
        continue
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": res}) + "\n")
    sys.stdout.flush()
'''


def _parse_pid_count(text: str) -> tuple[int, int]:
    parts = dict(item.split("=", 1) for item in text.strip().split())
    return int(parts["pid"]), int(parts["n"])


def _stop_daemon(sock) -> None:
    if sock.exists():
        try:
            mcp._sock_call(sock, {"op": "stop"}, timeout=2.0)
        except Exception:
            pass


def _wait_process_gone(pid: int, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)


@pytest.fixture()
def crashable_server(tmp_path, capsys):
    if not hasattr(socket, "AF_UNIX"):
        pytest.skip("Unix sockets required")
    script = tmp_path / "crashable_mcp.py"
    script.write_text(CRASHABLE_SERVER)
    assert cli.main(["mcp", "add", "crashy", "--persistent", "--", sys.executable, str(script)]) == 0
    capsys.readouterr()
    spec = session.load_settings()["mcp_servers"]["crashy"]
    sock = mcp._socket_path("crashy", spec)
    try:
        yield spec, sock
    finally:
        _stop_daemon(sock)


def test_persistent_server_restarts_after_crashing_during_a_call(crashable_server, capsys):
    _, sock = crashable_server
    assert cli.main(["mcp", "call", "crashy", "ping_pid", "--timeout", "10"]) == 0
    pid1, n1 = _parse_pid_count(capsys.readouterr().out)
    assert n1 == 1

    assert cli.main(["mcp", "call", "crashy", "ping_pid", "--timeout", "10"]) == 0
    pid1_again, n2 = _parse_pid_count(capsys.readouterr().out)
    assert (pid1_again, n2) == (pid1, 2)

    assert cli.main(["mcp", "call", "crashy", "crash", "--timeout", "10"]) == 1
    assert "the server stopped" in capsys.readouterr().err

    assert cli.main(["mcp", "call", "crashy", "ping_pid", "--timeout", "10"]) == 0
    pid2, n_after = _parse_pid_count(capsys.readouterr().out)
    assert pid2 != pid1 and n_after == 1

    assert cli.main(["mcp", "call", "crashy", "ping_pid", "--timeout", "10"]) == 0
    pid2_again, n_after_2 = _parse_pid_count(capsys.readouterr().out)
    assert (pid2_again, n_after_2) == (pid2, 2)
    assert sock.exists()


def test_persistent_server_restarts_after_child_exits_while_idle(crashable_server, capsys):
    _, _ = crashable_server
    assert cli.main(["mcp", "call", "crashy", "ping_pid", "--timeout", "10"]) == 0
    pid1, n1 = _parse_pid_count(capsys.readouterr().out)
    assert n1 == 1

    os.kill(pid1, signal.SIGKILL)
    _wait_process_gone(pid1)

    assert cli.main(["mcp", "call", "crashy", "ping_pid", "--timeout", "10"]) == 0
    pid2, n2 = _parse_pid_count(capsys.readouterr().out)
    assert pid2 != pid1 and n2 == 1


def test_persistent_daemon_exits_promptly_when_child_dies_while_idle(crashable_server):
    spec, sock = crashable_server
    daemon = threading.Thread(target=mcp.serve_daemon, args=("crashy", spec, 60.0), daemon=True)
    daemon.start()
    deadline = time.time() + 10.0
    while time.time() < deadline:
        if sock.exists():
            try:
                mcp._sock_call(sock, {"op": "ping"}, timeout=2.0)
                break
            except Exception:
                pass
        time.sleep(0.05)

    res = mcp._sock_call(sock, {"op": "call", "tool": "ping_pid", "arguments": {}}, timeout=5.0)
    pid1, _ = _parse_pid_count(mcp.result_text(res["result"]))
    os.kill(pid1, signal.SIGKILL)
    daemon.join(5.0)
    assert not daemon.is_alive()
    assert not sock.exists()


def test_normal_tool_error_keeps_persistent_server_alive(crashable_server, capsys):
    assert cli.main(["mcp", "call", "crashy", "ping_pid", "--timeout", "10"]) == 0
    pid1, n1 = _parse_pid_count(capsys.readouterr().out)
    assert n1 == 1

    assert cli.main(["mcp", "call", "crashy", "no_such_tool", "--timeout", "10"]) == 1
    assert "Unknown tool: no_such_tool" in capsys.readouterr().err

    assert cli.main(["mcp", "call", "crashy", "ping_pid", "--timeout", "10"]) == 0
    pid2, n2 = _parse_pid_count(capsys.readouterr().out)
    assert (pid2, n2) == (pid1, 2)


def test_unlink_socket_keeps_a_replacement_file_at_the_same_path(tmp_path):
    path = tmp_path / "server.sock"
    other = tmp_path / "replacement.sock"
    path.write_text("old")
    old_id = mcp._socket_id(path)
    other.write_text("new")
    other.replace(path)
    assert mcp._socket_id(path) != old_id
    mcp._unlink_socket(path, old_id)
    assert path.exists() and path.read_text() == "new"
    mcp._unlink_socket(path, mcp._socket_id(path))
    assert not path.exists()


def test_a_busy_daemon_is_not_replaced_when_another_client_times_out(crashable_server, monkeypatch):
    spec, sock = crashable_server
    busy, release, started = threading.Event(), threading.Event(), threading.Event()
    results = []

    class BlockingServer:
        transport = None

        def __init__(self, *args):
            self.calls = 0

        def __enter__(self):
            started.set()
            return self

        def __exit__(self, *args):
            pass

        def call(self, tool, arguments):
            self.calls += 1
            if tool == "hold":
                busy.set()
                release.wait(8)
            return {"calls": self.calls}

    def no_replacement(*args, **kwargs):
        pytest.fail("a slow ping must not start another daemon")

    monkeypatch.setattr(mcp, "Client", BlockingServer)
    monkeypatch.setattr(mcp.subprocess, "Popen", no_replacement)
    daemon = threading.Thread(target=mcp.serve_daemon, args=("crashy", spec, 1.0), daemon=True)
    daemon.start()
    assert started.wait(3)
    first = mcp.open_client("crashy", spec, timeout=10)
    worker = threading.Thread(target=lambda: results.append(first.call("hold", {})), daemon=True)
    worker.start()
    try:
        assert busy.wait(3)
        original = mcp._socket_id(sock)
        with pytest.raises(mcp.McpError, match="no answer from the server in 0.1 seconds"):
            with mcp.open_client("crashy", spec, timeout=0.1):
                pytest.fail("the first call is still running")
        assert original is not None and mcp._socket_id(sock) == original
        release.set()
        worker.join(3)
        with mcp.open_client("crashy", spec, timeout=3) as second:
            assert second.call("next", {}) == {"calls": 2}
        assert results == [{"calls": 1}]
    finally:
        release.set()
        worker.join(3)
        _stop_daemon(sock)
        daemon.join(3)
    assert not daemon.is_alive()


def test_a_refused_stale_socket_still_starts_a_server(crashable_server):
    spec, sock = crashable_server
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stale:
        stale.bind(str(sock))
    with mcp.open_client("crashy", spec, timeout=5) as client:
        _, count = _parse_pid_count(mcp.result_text(client.call("ping_pid", {})))
        assert count == 1


def test_a_late_daemon_start_cannot_displace_a_listening_server(crashable_server):
    spec, sock = crashable_server
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listening:
        listening.bind(str(sock))
        listening.listen()
        original = mcp._socket_id(sock)
        try:
            mcp.serve_daemon("crashy", spec, idle_s=0)
            assert original is not None and mcp._socket_id(sock) == original
        finally:
            mcp._unlink_socket(sock, original)


def test_a_non_socket_at_the_daemon_path_is_not_discarded(crashable_server):
    spec, sock = crashable_server
    sock.write_text("unrelated")
    try:
        with pytest.raises(mcp.McpError):
            with mcp.open_client("crashy", spec, timeout=1):
                pytest.fail("must not replace a regular file")
        assert sock.read_text() == "unrelated"
    finally:
        sock.unlink(missing_ok=True)
