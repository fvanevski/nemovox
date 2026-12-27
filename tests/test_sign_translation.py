"""Translation of on-screen signs recorded from a source track (#144 J2)."""
import json
from types import SimpleNamespace

import pytest

from nvidia_transcribe import sign_translation as sn
from nvidia_transcribe import source_track as st
from nvidia_transcribe.refinement import GlossaryConfig
from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError
from test_source_track_signs import card, line

LONG = "他自幼在青石村长大，由九位老人抚养成人。后来离开故乡，踏上寻找父亲的漫长旅程。"


def record(*cues, **kw):
    return st.signs(list(cues), "zh", duration_s=1000.0, alignment_sha256="a" * 64, **kw)


def signs():
    return record(card(100, 104, "山谷记 二"), line(110, 112), card(500, 503, "山谷记 二"), line(505, 507),
                  card(890, 892, "林青石"), card(892, 897, LONG), card(906, 909, "扫码关注官方账号\n加入粉丝群"))


def mt(rec, **override):
    """What the specialist batch returns, keyed by request row."""
    return {r["id"]: {"text": override.get(r["id"], f"MT {r['source_text']}".encode("ascii", "ignore").decode() + r["id"]),
                      "adapter": "hy_mt3_worker", "mt_receipt_sha256": "b" * 64} for r in sn.mt_rows(rec)}


CONTRACT = {"utterances": [
    {"id": "e1", "source_text": "林青石来了", "translated_text": "Lin Qingshi is here."},
    {"id": "e2", "source_text": "我去吃饭", "translated_text": "I'm going to eat."},
    {"id": "e3", "source_text": "回青石村吧", "translated_text": "Let's go back to Bluestone Village."}],
    "translation_review": {"status": "completed", "discourse_terms": [
        {"source": "青石村", "english": "Bluestone Village", "accepted_target_id": "e3",
         "status": "advisory_translation_interpretation",
         "interpretation": {"kind": "entity", "confidence": "supported", "sense": "a village"}}]}}


class Client:
    execution_fingerprint = "runtime-1"

    def __init__(self, answer=None, raises=None, finish="stop", purpose=lambda s: "content"):
        self.answer, self.raises, self.finish, self.calls = answer, raises, finish, []
        self.purpose = purpose

    def complete(self, *, messages, **kw):
        payload = json.loads(messages[1]["content"])
        self.calls.append(payload)
        if self.raises:
            raise self.raises
        answer = self.answer or (lambda s: f"English {s['id']}")
        rows = [{"id": s["id"], "english": answer(s), "purpose": self.purpose(s)} for s in payload["signs"]]
        return {"choices": [{"finish_reason": self.finish, "message": {
            "content": json.dumps({"signs": [r for r in rows if r["english"] is not None]})}}]}


def finish(tmp_path, client, rec=None, results=None, **kw):
    rec = rec or signs()
    kw = {"contract": CONTRACT, "glossary": GlossaryConfig(), "resume": True, **kw}
    return sn.finish(rec, mt(rec) if results is None else results, client=client,
                     checkpoint=tmp_path / sn.CHECKPOINT_NAME, **kw)


def by_class(doc):
    out = {}
    for s in doc["signs"]:
        out.setdefault(s["class"], []).append(s)
    return out


# --- machine translation requests ---------------------------------------------------

def test_repeated_card_is_requested_once():
    sources = [r["source_text"] for r in sn.mt_rows(signs())]
    assert sources.count("山谷记 二") == 1


def test_long_card_is_split_at_sentence_ends():
    text = "第一句话在这里说明他的出身来历与家族往事。" * 6
    rows = sn.mt_rows(record(card(890, 899, text)))
    assert len(rows) > 1 and "".join(r["source_text"] for r in rows) == text
    assert all(len(r["source_text"]) <= sn.PART_CHARS and r["source_text"].endswith("。") for r in rows)


# --- review -------------------------------------------------------------------------

def test_one_request_reviews_every_distinct_card_with_dialogue_renderings(tmp_path):
    client = Client()
    doc = finish(tmp_path, client)
    assert len(client.calls) == 1 and len(client.calls[0]["signs"]) == 4
    profile = next(s for s in client.calls[0]["signs"] if s["class"] == "profile")
    assert {"source": "青石村", "english": "Bluestone Village", "origin": "delivered_dialogue"} in profile["terms"]
    name = next(s for s in client.calls[0]["signs"] if s["source"] == "林青石")
    assert name["related_dialogue"][0] == {"source": "林青石来了", "english": "Lin Qingshi is here."}
    assert all(d["source"] != "我去吃饭" for s in client.calls[0]["signs"] for d in s["related_dialogue"])
    titles = by_class(doc)["title"]
    assert len(titles) == 2 and titles[0]["english"] == titles[1]["english"]
    assert {s["status"] for s in doc["signs"]} == {"reviewed"}


def test_operator_glossary_outranks_the_delivered_rendering(tmp_path):
    client = Client()
    finish(tmp_path, client, glossary=GlossaryConfig(translation_examples=(("青石村", "Qingshi Hamlet"),)))
    profile = next(s for s in client.calls[0]["signs"] if s["class"] == "profile")
    assert profile["terms"] == [{"source": "青石村", "english": "Qingshi Hamlet", "origin": "operator_glossary"}]


def test_short_titles_alone_cost_no_request(tmp_path):
    client = Client()
    doc = finish(tmp_path, client, record(card(100, 104, "山谷记 二"), line(110, 112)))
    assert client.calls == [] and doc["signs"][0]["status"] == "machine_translation"
    assert doc["signs"][0]["reason"] == "trivial_title" and doc["signs"][0]["english"]


def test_invalid_items_keep_their_machine_translation_and_spare_the_rest(tmp_path):
    answers = {"title": "山谷记 II", "name_caption": None, "profile": "He grew up in Bluestone Village."}
    doc = finish(tmp_path, Client(lambda s: "(Scan to follow)" if "扫码" in s["source"] else answers[s["class"]]))
    got = by_class(doc)
    assert (got["title"][0]["status"], got["title"][0]["reason"]) == ("machine_translation", "source_script_left")
    assert got["title"][0]["english"] == got["title"][0]["machine_translation"]
    assert got["name_caption"][0]["reason"] == "not_returned"
    assert got["profile"][0]["status"] == "reviewed"
    assert got["profile"][0]["term_agreement"] == [
        {"source": "青石村", "english": "Bluestone Village", "agrees": True}]
    assert doc["signs"][-1]["english"] == "Scan to follow"


def test_truncated_response_keeps_every_machine_translation(tmp_path):
    doc = finish(tmp_path, Client(finish="length"))
    assert {(s["status"], s["reason"]) for s in doc["signs"]} == {("machine_translation", "unusable_response")}


def test_review_off_keeps_machine_translations(tmp_path):
    doc = finish(tmp_path, None)
    assert {s["reason"] for s in doc["signs"]} == {"review_off"} and doc["review"]["requests"] == 0


def test_card_the_specialist_could_not_translate_is_unavailable_and_not_reviewed(tmp_path):
    rec, client = signs(), Client()
    results = mt(rec)
    failed = next(r["id"] for r in sn.mt_rows(rec) if r["source_text"] == "林青石")
    results[failed] = None
    entry = by_class(finish(tmp_path, client, rec, results))["name_caption"][0]
    assert entry["status"] == "unavailable" and entry["english"] is None and entry["deliver"] is False
    assert all(s["source"] != "林青石" for s in client.calls[0]["signs"])


def promotes(s):
    return "promotion" if "扫码" in s["source"] else "content"


def test_only_a_card_the_review_calls_promotion_is_withheld(tmp_path):
    doc = finish(tmp_path, Client(purpose=promotes))
    assert [s["source"][:2] for s in doc["signs"] if not s["deliver"]] == ["扫码"]
    assert [s["purpose"] for s in doc["signs"]] == ["content"] * 4 + ["promotion"]


def test_promotion_is_withheld_even_when_its_english_is_rejected(tmp_path):
    doc = finish(tmp_path, Client(lambda s: "扫码" if "扫码" in s["source"] else "Fine", purpose=promotes))
    assert (doc["signs"][-1]["reason"], doc["signs"][-1]["deliver"]) == ("source_script_left", False)


@pytest.mark.parametrize("client", [None, Client(finish="length"), Client(purpose=lambda s: "advert"),
                                    Client(purpose=lambda s: None)])
def test_without_a_valid_judgement_every_card_is_delivered(tmp_path, client):
    doc = finish(tmp_path, client)
    assert all(s["deliver"] and "purpose" not in s for s in doc["signs"])


def test_requests_stay_within_their_own_budget(tmp_path):
    many = record(*(card(300 + 5 * n, 303 + 5 * n, f"人物{chr(0x4e10 + n)}山") for n in range(60)))
    client = Client()
    doc = finish(tmp_path, client, many)
    assert len(client.calls) == sn.MAX_REQUESTS
    assert sum(s.get("reason") == "review_budget" for s in doc["signs"]) == 60 - sn.MAX_REQUESTS * sn.REQUEST_SIGNS


# --- receipts and resume ------------------------------------------------------------

def test_resume_reuses_the_received_review(tmp_path):
    first = finish(tmp_path, Client())
    again = Client()
    assert finish(tmp_path, again) == first and again.calls == []


def test_changed_inputs_regenerate_a_received_review(tmp_path):
    finish(tmp_path, Client())
    client = Client()
    finish(tmp_path, client, glossary=GlossaryConfig(translation_examples=(("青石村", "Qingshi Hamlet"),)))
    assert len(client.calls) == 1


def test_fresh_review_ignores_a_received_one(tmp_path):
    finish(tmp_path, Client())
    client = Client()
    finish(tmp_path, client, resume=False)
    assert len(client.calls) == 1


@pytest.mark.parametrize("resume", [True, False])
def test_unknown_attempt_fails_closed_and_is_never_replayed(tmp_path, resume):
    with pytest.raises(ResourceLifecycleError):
        finish(tmp_path, Client(raises=ResourceLifecycleError("ninfer_native_attempt_unverified")))
    client = Client()
    doc = finish(tmp_path, client, resume=resume)
    assert client.calls == [] and {s["reason"] for s in doc["signs"]} == {"unresolved_prior_attempt"}


def test_settled_failure_keeps_machine_translations(tmp_path):
    from nvidia_transcribe.ninfer_messages_client import VerifiedNativeError
    doc = finish(tmp_path, Client(raises=VerifiedNativeError({"error_code": "grammar_rejected"})))
    assert {s["reason"] for s in doc["signs"]} == {"review_failed"}


# --- specialist batch ----------------------------------------------------------------

def translate(tmp_path, monkeypatch, sign_rows, fail=()):
    from nvidia_transcribe import specialist_translation as spec
    from specialist_fakes import resources, native_row, batch
    from nvidia_transcribe.selected_models import digest
    from nvidia_transcribe.translation import TranslationConfig, translate_utterances
    calls = []

    def run(resource, items, lifecycle):
        calls.append((resource.adapter, [i["id"] for i in items]))
        rows = [native_row(resource.adapter, i, "length" if i["id"] in fail else "succeeded") for i in items]
        return rows, {**batch(resource.adapter), "row_sha256_by_id": {r["id"]: digest(r) for r in rows}}
    monkeypatch.setattr(spec, "run_mt", run)
    rows = [{"id": "e1", "source_text": "你好", "source_start": 1.0, "source_end": 2.0, "speaker_id": "S01"}]
    out, summary = translate_utterances(rows, source_language="zh", config=TranslationConfig(),
        lifecycle=SimpleNamespace(), specialist_resources=resources(),
        checkpoint_path=tmp_path / "mt.json", **({"signs": sign_rows} if sign_rows else {}))
    return calls, out, summary


def test_signs_share_the_dialogue_batch_after_it(tmp_path, monkeypatch):
    rows = sn.mt_rows(signs())
    calls, out, summary = translate(tmp_path, monkeypatch, rows)
    assert calls == [("hy_mt3_worker", ["e1", *(r["id"] for r in rows)])]
    assert summary["total_utterances"] == 1 and len(out) == 1
    assert set(summary["sign_translations"]) == {r["id"] for r in rows}
    assert translate(tmp_path, monkeypatch, rows)[0] == []  # resumed


def test_dialogue_receipts_do_not_depend_on_signs(tmp_path, monkeypatch):
    _, plain, summary = translate(tmp_path / "a", monkeypatch, [])
    _, signed, _ = translate(tmp_path / "b", monkeypatch, sn.mt_rows(signs()))
    assert "sign_translations" not in summary
    assert plain[0]["mt_receipt"]["request"] == signed[0]["mt_receipt"]["request"]
    assert plain[0]["mt_receipt"]["binding"] == signed[0]["mt_receipt"]["binding"]
    assert plain[0]["translated_text"] == signed[0]["translated_text"]


def test_failed_sign_never_starts_the_fallback_model(tmp_path, monkeypatch):
    rows = sn.mt_rows(signs())
    calls, _, summary = translate(tmp_path, monkeypatch, rows, fail={rows[0]["id"]})
    assert [c[0] for c in calls] == ["hy_mt3_worker"]
    assert summary["sign_translations"][rows[0]["id"]] is None


# --- bracketed speech ----------------------------------------------------------------

def test_bracketed_line_that_only_the_recording_speaks_is_not_a_sign():
    spoken = [{"start": 500.0, "end": 503.0, "text": "我一定要找到他"}]
    rec = record(line(480, 482), card(500, 503, "我一定要找到他"), unaligned_speech=spoken)
    assert rec["signs"] == []
    assert rec["excluded_cues"] == [{"cue_id": "cue-00001", "reason": "spoken_text"}]


def test_card_over_unrelated_speech_stays_a_sign():
    spoken = [{"start": 500.0, "end": 503.0, "text": "快走吧"}]
    assert len(record(card(500, 503, "三年之后"), unaligned_speech=spoken)["signs"]) == 1


# --- pipeline ------------------------------------------------------------------------

def job(tmp_path, monkeypatch, cards, **options):
    from nvidia_transcribe import recognition_hints as rh, subtitle_pipeline as pipeline
    from nvidia_transcribe.moss_recording import build_native_recording
    from specialist_fakes import install_mt, pipeline_bindings
    from test_recognition_hints import ASR
    from test_recording_review import Model, config
    monkeypatch.setenv("NEMOVOX_SERIES_GLOSSARY_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(rh, "source_tracks", lambda media, lang: [{"stream_index": 3, "title": "s"}])
    monkeypatch.setattr(rh, "read_track", lambda media, t: [
        *(line(i * 2 + 1, i * 2 + 2, text) for i, text in enumerate(ASR)), *cards])
    tmp_path.mkdir(exist_ok=True)
    media = tmp_path / "clip.wav"
    media.write_bytes(b"media")
    recording = build_native_recording({"path": str(media), "content_sha256": "c"}, "zh", {"model": "local"},
        {"text": "".join(f"[{i * 2 + 1}][S01]{t}[{i * 2 + 2}]" for i, t in enumerate(ASR)), "generated_tokens": 20,
         "max_new_tokens": 4096, "prompt_len": 20, "max_input_tokens": 131072}, 100.0, "audio")
    monkeypatch.setattr(pipeline, "validate_moss_contract", lambda *a, **k: None)
    raw = tmp_path / "recording.contract.json"
    raw.write_text(json.dumps(recording), encoding="utf-8")
    mt_calls = install_mt(monkeypatch, {r["id"]: "Fine." for r in recording["utterances"]}, joint="Machine text.")
    model, sign_client = Model(lambda t, p: {"corrected_text": "Fine."}), Client()

    class Both:
        def complete(self, *, messages, **kw):
            target = sign_client if '"signs"' in str(messages[1]["content"]) else model
            return target.complete(messages=messages, **kw)
    cfg = pipeline.SubtitlePipelineConfig(source_language="zh", source_quality="off", review_evidence="off",
                                          translation_review=config(), **options)
    out = tmp_path / "job"
    meta = pipeline.generate_subtitles(media, recording_contract_path=raw, output_dir=out,
                                       **pipeline_bindings(monkeypatch, Both(), cfg))
    return out, meta, mt_calls, sign_client


def test_pipeline_translates_signs_beside_unchanged_dialogue(tmp_path, monkeypatch):
    out, meta, mt_calls, client = job(tmp_path / "a", monkeypatch, [card(50, 53, "林青石")])
    doc = json.loads((out / sn.NAME).read_text())
    assert [s["english"] for s in doc["signs"]] == ["English s01"] and len(client.calls) == 1
    assert doc["signs_sha256"] == meta["recognition_hints"]["source_track_signs"]["sha256"]
    assert meta["signs"]["sha256"] == st.digest(doc) and len(mt_calls) == 1
    contract = json.loads((out / "translated.contract.json").read_text())
    assert "sign_translations" not in contract["translation"]
    plain, plain_meta, _, other = job(tmp_path / "b", monkeypatch, [])
    assert not (plain / sn.NAME).exists() and "signs" not in plain_meta and other.calls == []
    base = json.loads((plain / "translated.contract.json").read_text())
    text = lambda c: [(u["id"], u["source_text"], u["translated_text"]) for u in c["utterances"]]
    assert text(contract) == text(base)


def test_markup_is_removed_from_reviewed_text(tmp_path):
    doc = finish(tmp_path, Client(lambda s: "Taken from *Harbour Tales*, a **novel**"))
    assert {s["english"] for s in doc["signs"]} == {"Taken from Harbour Tales, a novel"}


def test_pipeline_records_the_text_in_the_cards_picture(tmp_path, monkeypatch):
    from nvidia_transcribe import presentation
    seen = {}

    def observe(path, source, cards):
        seen["cards"] = cards
        return {cards[0][0]: {"times_s": [51.0], "regions": [[0.1, 0.0, 0.9, 0.2]]}}
    monkeypatch.setattr(presentation, "observe_card_text", observe)
    out, meta, _, _ = job(tmp_path, monkeypatch, [card(50, 53, "林青石")])
    entry = json.loads((out / sn.NAME).read_text())["signs"][0]
    assert seen["cards"] == [(entry["cue_id"], 50.0, 53.0)]
    assert entry["picture_text"]["regions"] == [[0.1, 0.0, 0.9, 0.2]]
    assert meta["sign_cues"]["ass"][0]["moved_px"] > 0


# --- roadmap #143 review ------------------------------------------------------

def test_a_failed_second_request_keeps_the_first_review_on_resume(tmp_path):
    from nvidia_transcribe.ninfer_messages_client import VerifiedNativeError
    many = record(*(card(300 + 5 * n, 303 + 5 * n, f"人物{chr(0x4e10 + n)}山") for n in range(30)))

    class FailsSecond(Client):
        def complete(self, **kw):
            self.raises = VerifiedNativeError({"error_code": "grammar_rejected"}) if self.calls else None
            return super().complete(**kw)
    first = finish(tmp_path, FailsSecond(purpose=lambda s: "promotion"), many)
    assert sum(s["status"] == "reviewed" for s in first["signs"]) == sn.REQUEST_SIGNS
    again = Client()
    resumed = finish(tmp_path, again, many)
    assert again.calls == [] and [(s["english"], s["deliver"]) for s in resumed["signs"]] == [
        (s["english"], s["deliver"]) for s in first["signs"]]
    # The reviews of other inputs are not reused, and the failed attempt is still not replayed.
    other = finish(tmp_path, again, many, glossary=GlossaryConfig(translation_examples=(("人物", "Figure"),)))
    assert again.calls == [] and {s["reason"] for s in other["signs"]} == {"unresolved_prior_attempt"}


@pytest.mark.parametrize("answer,english", [
    ("[Li Ran] (Blood Sect Disciple)", "[Li Ran] (Blood Sect Disciple)"),
    ("(Blood Sect (Outer Court))", "Blood Sect (Outer Court)"), ("【Black City】", "Black City"),
])
def test_only_a_bracket_around_the_whole_answer_is_removed(tmp_path, answer, english):
    doc = finish(tmp_path, Client(lambda s: answer))
    assert {s["english"] for s in doc["signs"]} == {english}


def test_a_request_that_was_never_sent_is_asked_after_the_fix(tmp_path):
    from nvidia_transcribe.ninfer_messages_client import RequestNotSent
    with pytest.raises(RequestNotSent):
        finish(tmp_path, Client(raises=RequestNotSent("refused")))
    client = Client()
    finish(tmp_path, client)
    assert len(client.calls) == 1
