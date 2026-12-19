import base64
import json

from freehand import export, session


def append(directory, *records):
    (directory / "log").mkdir(exist_ok=True)
    with (directory / "log" / "journal.jsonl").open("a", encoding="utf-8") as journal:
        for record in records:
            journal.write(json.dumps(record) + "\n")


def test_html_keeps_the_original_image_slots_across_rewinds_and_missing_files(tmp_path):
    directory = session.create(tmp_path, interactive=True)
    data = [b"\x89PNG\r\n\x1a\n" + bytes([i]) * 32 for i in range(6)]
    paths = [export.store_image(directory, raw) for raw in data]
    paths[1].unlink()
    append(directory, {"kind": "user", "text": "first", "images": 2},
           {"kind": "user", "text": "withdrawn", "images": 1},
           {"kind": "user", "text": "withdrawn follow-up", "images": 1, "queued": True},
           {"kind": "rewind", "users": 1},
           {"kind": "user", "text": "replacement", "images": 1},
           {"kind": "user", "text": "more", "queued": True, "images": 1})
    page = export.export_html(directory)
    assert "withdrawn" not in page
    for i, raw in enumerate(data):
        assert (base64.b64encode(raw).decode() in page) == (i in (0, 4, 5))
    assert page.index("0001.png") < page.index("replacement") < page.index("0005.png") < page.index("0006.png")


def test_markdown_rewinds_whole_turns_not_queued_or_shared_messages(tmp_path):
    directory = session.create(tmp_path, interactive=True)
    append(directory, {"kind": "user", "text": "kept"}, {"kind": "user", "text": "follow-up", "queued": True},
           {"kind": "user", "text": "shared", "context_only": True}, {"kind": "assistant", "text": "visible"},
           {"kind": "user", "text": "discarded"}, {"kind": "assistant", "text": "discarded answer"},
           {"kind": "tool_call", "tool": "bash", "args": json.dumps({"command": "private-command"})},
           {"kind": "rewind", "users": 1}, {"kind": "user", "text": "second attempt"},
           {"kind": "rewind", "users": 1}, {"kind": "user", "text": "replacement"})
    markdown = session.export_markdown(directory)
    assert all(text in markdown for text in ("kept", "follow-up", "shared", "visible", "replacement"))
    assert not any(text in markdown for text in ("discarded", "private-command", "second attempt"))


def test_branch_exports_never_include_later_source_turns_or_attachments(tmp_path):
    directory = session.create(tmp_path, interactive=True)
    append(directory, {"kind": "user", "text": "first"}, {"kind": "assistant", "text": "first answer"},
           {"kind": "user", "text": "off branch", "images": 1}, {"kind": "assistant", "text": "private reply"})
    export.store_image(directory, b"\x89PNG\r\n\x1a\n" + b"old" * 10)
    branch = session.fork(directory, items=[], messages=[], rewind_users=1)
    export.store_image(branch, b"\x89PNG\r\n\x1a\n" + b"new" * 10)
    append(branch, {"kind": "user", "text": "new branch prompt", "images": 1})
    html = export.export_html(branch)
    for result in (html, session.export_markdown(branch)):
        assert "first answer" in result and "new branch prompt" in result
        assert "off branch" not in result and "private reply" not in result
    assert "0002.png" in html and "0001.png" not in html
    assert "private reply" in session.export_markdown(directory)
