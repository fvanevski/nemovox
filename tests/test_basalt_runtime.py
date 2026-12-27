"""Owned Basalt sessions: private configuration, identity and request proof (#189)."""
from dataclasses import replace
import json

import pytest

from nvidia_transcribe import basalt_messages_client as bm
from nvidia_transcribe import owned_model_unit, specialist_runtime
from nvidia_transcribe.basalt_runtime import BasaltSnapshot, available, private_config_text
from nvidia_transcribe.model_resources import ModelResource
from nvidia_transcribe.ninfer_messages_client import RequestNotSent
from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError
from nvidia_transcribe.review_evidence import rejected_visual_receipt
from nvidia_transcribe.selected_models import QWEN4_ENDPOINT, QWEN4_PORT

FORMAT = {"type": "json_schema", "schema": {"type": "object"}}
MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


@pytest.fixture
def resource(tmp_path):
    for name in ("bin", "serve", ".venv/bin"):
        (tmp_path / name).mkdir(parents=True)
    for name in ("bin/basalt", ".venv/bin/python"):
        (tmp_path / name).write_text("x")
        (tmp_path / name).chmod(0o700)
    (tmp_path / "serve/server.py").write_text("pass\n")
    (tmp_path / "model.basalt").write_text("weights")
    (tmp_path / "config.json").write_text(json.dumps({
        "version": 2,
        "server": {"host": "0.0.0.0", "port": 8001, "web-port": 9000, "lazy": True, "force-call-on-reopen": True},
        "engine": {"spec": 16, "conversation-cache-disk-mib": 4096},
        "models": [{"alias": "chat", "model": str(tmp_path / "model.basalt"), "max-context": 262144,
                    "max-running": 1, "vision": "dynamic"}]}))
    return ModelResource("other", "basalt", "chat", QWEN4_ENDPOINT, checkpoint_path=str(tmp_path / "model.basalt"),
                         engine_path=str(tmp_path / "bin/basalt"), runtime_config_path=str(tmp_path / "config.json"),
                         runtime_cwd=str(tmp_path))


def edit(resource, change):
    path = resource.runtime_config_path
    document = json.loads(open(path).read())
    change(document)
    open(path, "w").write(json.dumps(document))


def test_the_private_session_is_loopback_only_and_keeps_no_dialogue(resource):
    snapshot = BasaltSnapshot.observe(resource)
    private = json.loads(private_config_text(snapshot.config_text, snapshot.checkpoint.path))
    assert private["server"] == {"host": "127.0.0.1", "port": QWEN4_PORT, "request-lines": True,
                                 "force-call-on-reopen": True}
    assert private["engine"] == {"spec": 16, "conversation-cache-disk-mib": 0}
    assert private["models"] == json.loads(snapshot.config_text)["models"]


@pytest.mark.parametrize("section", ["engine", "model"])
@pytest.mark.parametrize("spelling", ["conversation-cache-{}", "--Conversation_Cache_{}"])
def test_no_section_or_spelling_keeps_the_disk_cache(resource, section, spelling):
    settings = {spelling.format("disk-mib"): 4096, spelling.format("dir"): "/shared"}
    edit(resource, lambda d: (d["engine"].clear(),
                              (d["engine"] if section == "engine" else d["models"][0]).update(settings)))
    snapshot = BasaltSnapshot.observe(resource)
    private = json.loads(private_config_text(snapshot.config_text, snapshot.checkpoint.path))
    assert private["engine"] == {"conversation-cache-disk-mib": 0}
    assert not [k for k in private["models"][0] if "cache" in k.lower()]


def test_shared_engine_settings_count_unless_the_model_entry_overrides(resource):
    def move(document):
        model = document["models"][0]
        document["engine"].update({"vision": model.pop("vision"), "max_context": model.pop("max-context")})
    edit(resource, move)
    snapshot = BasaltSnapshot.observe(resource)
    assert snapshot.vision and snapshot.context_limit == 262144
    edit(resource, lambda d: d["models"][0].update(vision="off"))
    assert not BasaltSnapshot.observe(resource).vision


def test_the_session_key_stays_out_of_the_arguments(resource, tmp_path):
    root = tmp_path / "session"
    root.mkdir()
    snapshot = BasaltSnapshot.observe(resource)
    config = specialist_runtime.private_basalt_config(root, snapshot, api_key="k" * 64)
    argv = snapshot.argv(config, root / "session.key")
    assert "k" * 64 not in " ".join(argv) + config.read_text()
    assert (root / "session.key").read_text().strip() == "k" * 64
    assert (root / "session.key").stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("change", [
    lambda d: d["models"].append(d["models"][0]),
    lambda d: d["models"][0].update(alias="other"),
    lambda d: d["models"][0].update({"max-running": 2}),
    lambda d: (d["models"][0].pop("max-running"), d["engine"].update({"max-running": 4})),
    lambda d: (d["models"][0].pop("max-running"), d["models"][0].update({"--Max_Running": 4})),
    lambda d: d["models"][0].update({"max_running": 1}),  # the same option twice
    lambda d: d["engine"].update({"trace-dir": "/shared"}),
    lambda d: d["models"][0].update({"diag_dump": "/shared"}),
    lambda d: d["models"][0].update({"vision-exe": "/other"}),
    lambda d: d["models"][0].update({"api_key": "shared"}),
    lambda d: d["models"][0].update(model="/elsewhere.basalt"),
    lambda d: d["server"].update({"api-key": "shared"}),
    lambda d: d.update(version=1),
])
def test_unsupported_configurations_are_not_admitted(resource, change):
    assert available(resource)
    edit(resource, change)
    assert not available(resource)
    with pytest.raises((ValueError, OSError)):
        BasaltSnapshot.observe(resource)


def test_identity_follows_the_engine_the_server_and_the_pack(resource, tmp_path):
    seen = {BasaltSnapshot.observe(resource).identity}
    for name in ("bin/basalt", "serve/server.py", "model.basalt"):
        before = BasaltSnapshot.observe(resource)
        (tmp_path / name).write_text("changed content")
        with pytest.raises(ValueError, match="changed_during_execution"):
            before.check(content=True)
        seen.add(BasaltSnapshot.observe(resource).identity)
    assert len(seen) == 4
    assert replace(resource, checkpoint_path="/m/z").fingerprint() != resource.fingerprint()


def test_basalt_units_use_the_owned_port(tmp_path):
    owned_model_unit.OwnedUnit(tmp_path, "basalt", ["x"], tmp_path, port=QWEN4_PORT)
    with pytest.raises(ValueError, match="selected_unit_port"):
        owned_model_unit.OwnedUnit(tmp_path, "basalt", ["x"], tmp_path, port=8001)


class Guard:
    endpoint = QWEN4_ENDPOINT
    session_id = "a" * 32
    runtime_identity = "identity"
    _api_key = "0" * 64
    supported_efforts = ["xhigh", "high", "low", "none"]

    def __init__(self, root):
        self.root, self.failed = root, False

    def __call__(self):
        pass

    def mark_failed(self):
        self.failed = True


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A scripted Basalt server: metrics, log and replies, with one fault at a time."""
    log = tmp_path / "worker-private.log"
    log.write_text("[server] ready\n")
    state = {"mode": "normal", "posts": 0, "rows": [], "stop": "end_turn",
             "totals": {"since": 1000, "requests": 0, "prompt": 0, "reused": 0, "written": 0}}

    def send(http, method, path, **kwargs):
        assert kwargs["headers"]["Authorization"] == "Bearer " + Guard._api_key
        if path == "/metrics":
            return 200, json.dumps({
                "engine": {"model": "chat", "commit": "abc"}, "requests": state["rows"], "totals": state["totals"],
                "live": {"queued": 0, "slots": {"active": 0, "queue_depth": 0}}}).encode()
        state["posts"] += 1
        mode, stop = state["mode"], state["stop"]
        if mode == "http_error":
            return 500, b"{}"
        n = state["totals"]["requests"] + (2 if mode == "foreign_request" else 1)
        state["totals"] = {**state["totals"], "requests": n, "prompt": 100 * n, "reused": 40 * n, "written": 30 * n}
        finish = "length" if stop == "max_tokens" else "stop"
        state["rows"] = [{"id": f"r_{n:04d}", "path": "/v1/messages", "prompt_tokens": 100, "reused": 40,
                          "output_tokens": 30, "finish": finish}, *state["rows"]]
        written = 31 if mode == "log_mismatch" else 30
        with log.open("a") as handle:
            handle.write("[server] thinking budget reached (20 tokens), wrapping up\n")
            if mode != "no_log":
                handle.write(f"[server] s1 done  pp=100/40c 0.3s 19746t/s  tg={written} 684.6t/s acc=64%  end={finish}\n")
        return 200, json.dumps({
            "type": "message", "role": "assistant", "model": "chat", "id": f"msg_{n}", "stop_reason": stop,
            "content": [{"type": "text", "text": "{}"}],
            "usage": {"input_tokens": 61 if mode == "usage_mismatch" else 60, "cache_read_input_tokens": 40,
                      "output_tokens": 30}}).encode()

    monkeypatch.setattr(bm, "read_response", send)
    monkeypatch.setattr(bm.BasaltMessagesTextClient, "settle_s", 0.0)
    journal = NInferAttemptJournal(tmp_path / "review.json")
    client = bm.BasaltMessagesTextClient(base_url=QWEN4_ENDPOINT, model="chat", owner_guard=Guard(tmp_path),
                                         context_limit=262144, attempt_journal=journal)
    return client, journal, state


def ask(client, **kwargs):
    return client.complete(**{"messages": MESSAGES, "max_tokens": 8192, "response_format": FORMAT,
                              "thinking_budget": 2048, "reasoning_effort": "high", **kwargs})


def test_each_reply_is_matched_to_one_new_server_request(server):
    client, journal, _ = server
    for number in (1, 2):
        reply = ask(client)
        attempt = reply["_client_request_diagnostics"]["completion_attempts"][0]
        assert attempt["native_request_id"] == number and attempt["thinking_budget_reached"] is True
        assert attempt["reported_thinking_tokens"] is None  # not reported by Basalt, so not invented
        journal.check_clear()
    assert reply["_client_request_diagnostics"]["protocol"] == "basalt_anthropic_messages"
    assert reply["usage"]["prompt_tokens"] == 100 and reply["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("mode", ["http_error", "foreign_request", "usage_mismatch", "log_mismatch", "no_log"])
def test_an_unproven_reply_is_kept_and_never_repeated(server, mode):
    client, journal, state = server
    state["mode"] = mode
    with pytest.raises(ResourceLifecycleError, match="ValueError"):
        ask(client)
    assert journal.pending.exists() and client.owner_guard.failed
    with pytest.raises(ResourceLifecycleError):
        ask(client)
    assert state["posts"] == 1


def test_a_length_stop_retries_once_with_the_larger_limit(server):
    client, _, state = server
    state["stop"] = "max_tokens"
    reply = ask(client, retry_max_tokens=16384)
    attempts = reply["_client_request_diagnostics"]["completion_attempts"]
    assert [a["max_tokens"] for a in attempts] == [8192, 16384]
    assert reply["choices"][0]["finish_reason"] == "length"


def test_an_unsupported_effort_is_refused_before_any_request(server):
    client, journal, state = server
    with pytest.raises(RequestNotSent, match="does not support effort 'medium'"):
        ask(client, reasoning_effort="medium")
    assert state["posts"] == 0
    journal.check_clear()


def test_a_rejected_picture_answer_keeps_its_basalt_receipt(server):
    client, _, _ = server
    receipt = rejected_visual_receipt(ask(client))
    assert receipt["accounting_status"] == "native_terminal_retained"
    kept = receipt["completion_attempts"][0]
    assert kept["native_runtime"] == "basalt" and kept["model_thinking_tokens"] is None


@pytest.mark.parametrize("position,posts", [(1, 0), (2, 1), (3, 1)])
def test_lost_ownership_at_any_check_settles_nothing(server, monkeypatch, position, posts):
    """Before sending, on receipt and before settling; no caller repeats these checks."""
    client, journal, state = server
    checks = []

    def check(self):
        checks.append(1)
        if len(checks) == position:
            raise ResourceLifecycleError("ninfer_ownership_or_identity_changed")
    monkeypatch.setattr(Guard, "__call__", check)
    with pytest.raises(ResourceLifecycleError):
        ask(client)
    assert state["posts"] == posts and journal.pending.exists() is bool(posts)
    assert not journal.terminal.exists()
