import io
import threading

import pytest
from rich.console import Console

from freehand import session, ui
from freehand.runtime.agent import Cancelled
from freehand.snapshots import Snapshots


@pytest.fixture
def terminal(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    directory = session.create(work, interactive=True, overrides={"auth": "none"})
    return ui.Interactive(directory, work, console=Console(file=io.StringIO(), width=120))


@pytest.mark.parametrize("failure", [Cancelled, KeyboardInterrupt, RuntimeError])
def test_undo_after_a_stopped_turn_only_reverts_its_own_edits(terminal, failure):
    app = terminal
    personal, created = app.cwd / "personal.txt", app.cwd / "made.txt"
    personal.write_text("before")

    def stop(interactive):
        assert app.agent.tools_gate.wait(5)
        created.write_text("made while running")
        raise failure()

    app.agent.run_turn = stop
    assert not app.send("make a file")
    assert app.snaps.entries()[-1].get("end")
    personal.write_text("personal edit")
    later = app.cwd / "new.txt"
    later.write_text("later work")
    app.select = lambda *a, **kw: 1
    app.command("/undo")
    assert not created.exists() and not app.snaps.entries()
    assert personal.read_text() == "personal edit" and later.read_text() == "later work"
    output = app.c.file.getvalue()
    assert "made.txt" in output and "personal.txt" not in output and "new.txt" not in output


def test_unfinished_checkpoint_cannot_restore_files_but_allows_conversation_rewind(terminal):
    app = terminal
    commit = app.snaps.checkpoint("incomplete")
    app.save_messages([{"items": 0, "commit": commit, "text": "incomplete", "time": 1}])
    app.agent.items.append(app.agent.provider.user([{"type": "input_text", "text": "incomplete"}]))
    app.agent.journal("user", text="incomplete")
    later = app.cwd / "new.txt"
    later.write_text("mine")
    app.select = lambda *a, **kw: pytest.fail("must not offer unsafe restore")
    app.command("/undo")
    assert "no recorded turn end" in app.c.file.getvalue()
    assert app.snaps.entries()[-1]["commit"] == commit
    app.select = lambda *a, **kw: 0
    app.rewind()
    assert not app.agent.items and later.read_text() == "mine"


def test_fork_after_rewind_keeps_only_the_visible_turns_checkpoints(terminal):
    app = terminal
    first, later = app.cwd / "first.txt", app.cwd / "later.txt"
    for path in (first, later):
        commit = app.snaps.checkpoint(path.name)
        app.save_messages(app.messages() + [{"items": len(app.agent.items), "commit": commit, "text": path.name,
                                             "time": 1}])
        app.agent.items.append(app.agent.provider.user([{"type": "input_text", "text": path.name}]))
        app.agent.journal("user", text=path.name)
        path.write_text(path.name)
        app.snaps.finish(commit, app.snaps.diff(commit, max_chars=0)["to"])
    choices = iter([1, 1])
    app.select = lambda *a, **kw: next(choices)
    app.rewind()
    source_entries = app.snaps.entries()
    branch = session.fork(app.dir)
    copy = Snapshots(branch, app.cwd)
    assert [entry["label"] for entry in copy.entries()] == [first.name]
    copy.undo(require_end=True)
    assert not first.exists() and later.read_text() == later.name
    assert app.snaps.entries() == source_entries


def test_stop_before_the_first_snapshot_finishes_cannot_claim_later_work(terminal, monkeypatch):
    app = terminal
    release = threading.Event()
    checkpoint = app.snaps.checkpoint

    def slow(label):
        assert release.wait(5)
        return checkpoint(label)

    def stop(interactive):
        raise Cancelled()

    monkeypatch.setattr(app.snaps, "checkpoint", slow)
    app.agent.run_turn = stop
    later = app.cwd / "new.txt"
    try:
        assert not app.send("cancel before the tools can run")
        later.write_text("personal")
    finally:
        release.set()
    app._wait_snapshot()
    entry, = app.snaps.entries()
    assert entry["commit"] == entry["end"]
    later.write_text("changed again")
    app.select = lambda *a, **kw: pytest.fail("no changes to confirm")
    app.command("/undo")
    assert not app.snaps.entries() and later.read_text() == "changed again"


def test_undo_confirmation_does_not_authorize_a_different_turn(terminal):
    app = terminal
    first, later = app.cwd / "first", app.cwd / "later"

    def make(path):
        commit = app.snaps.checkpoint(path.name)
        path.write_text(path.name)
        app.snaps.finish(commit, app.snaps.diff(commit, max_chars=0)["to"])

    def confirm(*args, **kwargs):
        make(later)
        return 1

    make(first)
    app.select = confirm
    app.command("/undo")
    assert first.is_file() and later.is_file()
    assert len(app.snaps.entries()) == 2
    assert "checkpoint changed" in app.c.file.getvalue()


def test_a_branch_before_a_later_reply_excludes_its_checkpoint(terminal):
    from freehand.control import Controller

    controller = Controller(terminal.dir, terminal.cwd)
    for name in ("kept", "later"):
        start = controller.snaps.checkpoint(name)
        controller.save_messages([*controller.messages(), {"text": name, "commit": start,
                                                            "items": len(controller.agent.items)}])
        controller.agent.items.append(controller.agent.provider.user([{"type": "input_text", "text": name}]))
        controller.agent.journal("user", text=name)
        (controller.cwd / name).write_text(name)
        controller.snaps.finish(start, controller.snaps.diff(start, max_chars=0)["to"])
    branch = Snapshots(controller.branch(0), controller.cwd)
    assert [entry["label"] for entry in branch.entries()] == ["kept"]
    branch.undo(require_end=True)
    assert (controller.cwd / "later").read_text() == "later"
    assert len(controller.snaps.entries()) == 2
