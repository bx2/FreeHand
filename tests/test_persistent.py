"""OpenAI persistent reasoning over the existing Responses transports."""
from __future__ import annotations

import json
import re
import threading

import pytest

from fake_ws import FakeResponsesWS
from fakes import FakeResponses, call, make_session, meta, say, transcript
from freehand import cli, session
from freehand.runtime import agent as runtime, auth, providers
from repl_driver import Driver, wait_until
import test_web_e2e_more as web

page = web.page

MODEL = "gpt-6.3-astra"
PERSISTENT = {"experimental": {"persistent": {"deadline": "24h"}}}
DEADLINE = {"type": "reasoning_deadline", "id": "rd_1", "deadline": "2026-12-19T10:00:00Z", "reason": "activated"}
TIMING = [DEADLINE, {"type": "current_time_reminder", "id": "ctr_1", "current_time": "2026-12-18T10:00:00Z"},
          {"type": "clock_call", "id": "cc_1", "call_id": "time"},
          {"type": "clock_call_output", "id": "cco_1", "call_id": "time", "output": "2026-12-18T10:01:00Z"}]


@pytest.mark.parametrize("transport", ["http", "websocket", "fallback"])
def test_api_key_replays_hosted_clock_phase_and_tool_output(tmp_path, monkeypatch, transport):
    script = [[*TIMING, {**say("Working"), "phase": "commentary"}, call("bash", 1, command="echo checked")],
              [{**say("Done"), "phase": "final_answer"}], [say("Next")]]
    srv = (FakeResponses(script) if transport == "http" else
           FakeResponsesWS(script, refuse=404 if transport == "fallback" else None))
    try:
        h = make_session(tmp_path, srv.url, auth="api_key", model=MODEL, reasoning_effort="persistent",
                         reasoning_summary="auto", stream=False, max_output_tokens=2048, mid_turn_steering=True)
        monkeypatch.setattr(providers, "api_key", lambda env: "mock")
        agent = runtime.Agent(h)
        agent.start()
        agent.steerable = transport != "http"
        assert agent.submit("Check") == ("replied", "Done")
        assert agent.meta["auth"] == "api_key" and agent.meta["tool_calls"] == 1
        assert agent.submit("Next task") == ("replied", "Next")
    finally:
        srv.close()
    bodies = srv.requests if transport == "http" else srv.http if transport == "fallback" else srv.creates
    assert len(bodies) == 3
    for body in bodies:
        assert body["reasoning"] == {**PERSISTENT, "summary": "auto"}
        assert body["tools"] == [*agent.tools, {"type": "clock"}]
        assert body["store"] is False and body["include"] == ["reasoning.encrypted_content"]
        assert "background" not in body and "previous_response_id" not in body
        assert body["max_output_tokens"] == 2048
        if transport != "websocket":
            assert body["stream"] is False
    items = bodies[1]["input"]
    assert [it for it in items if it["type"] in providers.Responses.timing_items] == TIMING
    assert [it["phase"] for it in bodies[2]["input"] if "phase" in it] == ["commentary", "final_answer"]
    assert [it.get("call_id") for it in items if it["type"] == "function_call_output"] == ["call_bash_1"]
    if transport == "http":
        assert any(it.get("encrypted_content") == "enc0" for it in items)
    agent.cfg["reasoning_effort"] = "high"
    fixed = agent.provider.body(agent, False)
    assert fixed["tools"] == agent.tools and fixed["reasoning"] == {"effort": "high", "summary": "auto"}
    assert not any(it["type"] in providers.Responses.timing_items or "phase" in it for it in fixed["input"])


@pytest.mark.parametrize("flags", [["--persistent"], ["--model", MODEL, "--effort", "persistent"]])
def test_cli_persistent_uses_existing_chatgpt_sign_in(tmp_path, monkeypatch, flags):
    monkeypatch.chdir(tmp_path)
    srv = FakeResponses([[say("ok")], [say("again")]])
    try:
        monkeypatch.setattr(providers.Responses, "api_base", srv.url)
        monkeypatch.setattr(auth.Store, "has_login", lambda self: True)
        monkeypatch.setattr(auth.Store, "access_token", lambda self, force=False: "mock")
        monkeypatch.setattr(providers, "api_key", lambda env: pytest.fail("unexpected API key lookup"))
        assert cli.main([*flags, "-p", "Start"]) == 0
        assert cli.main(["-c", "-p", "Continue"]) == 0
    finally:
        srv.close()
    assert len(srv.requests) == 2
    assert all(b["model"] == MODEL and {"type": "clock"} not in b["tools"] for b in srv.requests)
    assert all(b["reasoning"]["effort"] == "disabled" for b in srv.requests)
    assert meta(next(session.sessions_dir().iterdir()))["auth"] == "chatgpt"
    assert "reasoning_effort" not in session.read_settings()


@pytest.mark.parametrize("transport", ["http", "websocket", "fallback"])
def test_chatgpt_uses_local_clock_and_one_deadline_per_turn(tmp_path, monkeypatch, transport):
    script = [[{**call("curr_time", 1), "namespace": "clock"}],
              [{**call("sleep", 2, duration_ms=1), "namespace": "clock"}],
              [{**say("Done"), "phase": "final_answer"}], [say("Next")]]
    srv = (FakeResponses(script) if transport == "http" else
           FakeResponsesWS(script, refuse=404 if transport == "fallback" else None))
    try:
        h = make_session(tmp_path, srv.url, auth="chatgpt", model=MODEL, reasoning_effort="persistent",
                         reasoning_summary="auto", stream=False, max_output_tokens=2048, mid_turn_steering=True)
        monkeypatch.setattr(auth.Store, "access_token", lambda self, force=False: "mock")
        agent = runtime.Agent(h)
        agent.start()
        agent.steerable = transport != "http"
        assert agent.submit("Check the clock") == ("replied", "Done")
        assert agent.meta["tool_calls"] == 2 and agent.meta["bash_calls"] == 0
        deadline = agent.meta["persistent_deadline"]
        agent.meta["persistent_deadline"] = 1
        assert agent.submit("Next task") == ("replied", "Next")
        assert agent.meta["persistent_deadline"] > deadline
    finally:
        srv.close()
    bodies = srv.requests if transport == "http" else srv.http if transport == "fallback" else srv.creates
    assert len(bodies) == 4
    for body in bodies:
        assert body["reasoning"] == {"effort": "disabled", "summary": "auto"}
        assert body["tools"][:-1] == agent.tools
        clock = body["tools"][-1]
        assert clock["type"] == "namespace" and clock["name"] == "clock"
        assert [t["name"] for t in clock["tools"]] == ["curr_time", "sleep"]
        assert body["store"] is False and "max_output_tokens" not in body
        if transport != "websocket":
            assert body["stream"] is True
        note = body["input"][-1]
        assert note["role"] == "developer" and "<current_time_reminder>" in note["content"][0]["text"]
    for body in bodies[:3]:
        assert providers.utc_time(deadline) in body["input"][-1]["content"][0]["text"]
    items = bodies[2]["input"]
    assert [it.get("namespace") for it in items if it["type"] == "function_call"] == ["clock", "clock"]
    results = [it["output"] for it in items if it["type"] == "function_call_output"]
    assert re.fullmatch(r"It is .* UTC\.", results[0]) and results[1].startswith("Waited")
    assert not any("<persistent_mode>" in str(it) for it in transcript(h))
    agent.cfg["reasoning_effort"] = "high"
    fixed = agent.provider.body(agent, True)
    assert fixed["tools"] == agent.tools and fixed["reasoning"] == {"effort": "high", "summary": "auto"}
    assert "<persistent_mode>" not in str(fixed)


def test_local_sleep_wakes_for_messages_and_cancellation(tmp_path):
    agent = runtime.Agent(tmp_path)
    agent.meta["persistent_deadline"] = runtime.now() + 60
    assert "requires" in agent.clock_sleep(-1)
    timer = threading.Timer(0.01, agent.queue_message, args=("stop waiting",))
    timer.start()
    try:
        assert "interrupted" in agent.clock_sleep(2000)
        assert agent.take_inbox() == ["stop waiting"]
    finally:
        timer.join()
    agent.cancel()
    with pytest.raises(runtime.Cancelled):
        agent.clock_sleep(2000)


def test_local_deadline_survives_restart_and_caps_sleep(tmp_path, monkeypatch):
    h = make_session(tmp_path, "http://127.0.0.1:1", auth="chatgpt", model=MODEL, reasoning_effort="persistent")
    agent = runtime.Agent(h)
    agent.start()
    agent.meta["persistent_deadline"] = runtime.now() - 1
    agent.save_meta()
    resumed = runtime.Agent(h)
    assert resumed.start()
    monkeypatch.setattr(resumed, "_sleep", lambda _: pytest.fail("slept past deadline"))
    monkeypatch.setattr(resumed, "call_model", lambda: pytest.fail("sent request past deadline"))
    assert resumed.clock_sleep(43200000).startswith("Waited")
    status, summary = resumed.run_turn()
    assert status == "error" and "deadline" in summary


def test_persistent_is_never_an_automatic_effort_choice(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cfg = session.new_config(tmp_path, interactive=True, overrides={"model": MODEL})
    offered = session.model_efforts(cfg)
    assert "persistent" in offered and cfg["reasoning_effort"] == "high"
    assert session.fit_effort("none", offered) == "low"
    assert "persistent" not in session.model_efforts({**cfg, "provider": providers.CHAT})
    cfg["reasoning_effort"] = "persistent"
    assert session.model_changes(cfg, "gpt-6.2-astra")["reasoning_effort"] == "high"
    assert cli.main(["--persistent", "--model", "gpt-6.2-astra", "-p", "hi"]) == 2
    assert MODEL in capsys.readouterr().err
    with pytest.raises(SystemExit, match="2"):
        cli.main(["--persistent", "--effort", "high", "-p", "hi"])


def test_terminal_can_select_and_leave_persistent_mode(tmp_path):
    srv = FakeResponses([[say("ok")], [say("again")]])
    try:
        d = session.create(tmp_path, interactive=True, overrides={"model": MODEL, "api_base": srv.url})
        drv = Driver(d, tmp_path)
        try:
            for effort in ("persistent", "medium"):
                drv.send(f"/effort {effort}\r")
                wait_until(lambda: f"Reasoning effort: {effort}" in drv.out)
                drv.turn("go")
        finally:
            drv.quit()
    finally:
        srv.close()
    assert [r["reasoning"] for r in srv.requests] == [{**PERSISTENT, "summary": "auto"},
                                                       {"effort": "medium", "summary": "auto"}]


def test_browser_persistent_picker_starts_a_persistent_turn(tmp_path, page, monkeypatch):
    srv = FakeResponses([[say("Finished")]])
    monkeypatch.setattr("freehand.ui._fetch_models", lambda cfg: [MODEL, "other"])
    session.save_setting("model", MODEL)
    httpd, _ = web.serve(tmp_path, srv.url, page)
    try:
        page.set_viewport(360, 720)
        page.eval("$('model').click()")
        button = "[...document.querySelectorAll('.pop.models .seg button')].find(b => b.textContent === 'Persistent')"
        page.wait_for(f"Boolean({button})")
        assert page.eval(f"{button}.getBoundingClientRect().right <= innerWidth")
        page.eval(f"{button}.click()")
        page.wait_for("effortNow() === 'persistent'")
        web.send(page, "go")
        page.wait_for(f"{web.IDLE} && document.body.innerText.includes('Finished')")
        assert srv.requests[0]["reasoning"] == {**PERSISTENT, "summary": "auto"}
        assert page.eval("fitEffort('persistent', [])") == "high"
        assert not page.exceptions
    finally:
        web.stop(httpd, srv)


def test_rejected_persistent_setting_does_not_discard_reasoning_or_retry(tmp_path, monkeypatch):
    h = make_session(tmp_path, "http://127.0.0.1:1", model=MODEL, reasoning_effort="persistent")
    agent = runtime.Agent(h)
    agent.start()
    reasoning = {"type": "reasoning", "encrypted_content": "enc0", "summary": []}
    agent.items = [reasoning]
    agent.save_transcript()
    attempts = []

    def reject():
        attempts.append(1)
        raise runtime.ModelError(400, "reasoning.experimental.persistent is unavailable")

    monkeypatch.setattr(agent, "call_model", reject)
    status, summary = agent.submit("work")
    assert status == "error" and "persistent is unavailable" in summary
    assert len(attempts) == 1 and reasoning in transcript(h)


def test_deadline_expiry_preserves_output_and_ends_the_turn(tmp_path, monkeypatch):
    h = make_session(tmp_path, "http://127.0.0.1:1", model=MODEL, reasoning_effort="persistent")
    agent = runtime.Agent(h)
    agent.start()
    replies = iter([{"status": "incomplete", "incomplete_details": {"reason": "reasoning_deadline_exceeded"},
                     "output": [DEADLINE, say("Partial result")]}])
    monkeypatch.setattr(agent, "call_model", lambda: next(replies))
    status, summary = agent.submit("work")
    assert status == "error" and "deadline" in summary
    assert DEADLINE in transcript(h) and "Partial result" in json.dumps(transcript(h))


@pytest.mark.parametrize("plan", [False, True])
def test_persistent_compaction_keeps_the_deadline_and_summary_tool_free(tmp_path, monkeypatch, plan):
    srv = FakeResponses([[say("checkpoint")], [say("done")]])
    try:
        monkeypatch.setattr(auth.Store, "access_token", lambda self, force=False: "mock")
        h = make_session(tmp_path, srv.url, model=MODEL, auth="chatgpt" if plan else "api_key",
                         reasoning_effort="persistent",
                         compaction={"enabled": True, "threshold_tokens": 2000, "keep_recent_tokens": 200})
        agent = runtime.Agent(h)
        agent.start()
        agent.items = [agent.provider.user([{"type": "input_text", "text": "first"}])]
        if plan:
            deadline = agent.meta["persistent_deadline"] = runtime.now() + 120
        else:
            agent.items.append(DEADLINE)
        agent.items += [say("old" * 5000), agent.provider.user([{"type": "input_text", "text": "next" * 250}])]
        agent.save_transcript()
        assert agent.run_turn() == ("done", "done")
    finally:
        srv.close()
    summary, continuation = srv.requests
    assert summary["tools"] == [] and summary["reasoning"] == {"effort": "low"}
    if plan:
        assert continuation["reasoning"] == {"effort": "disabled"}
        assert providers.utc_time(deadline) in continuation["input"][-1]["content"][0]["text"]
    else:
        assert continuation["reasoning"] == PERSISTENT and continuation["input"].count(DEADLINE) == 1
