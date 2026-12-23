"""Automatic series glossaries: identity, operator selection, accumulation and advisory use."""
import json

import pytest

from nvidia_transcribe import series_glossary as sg
from nvidia_transcribe.recording_context import relevant_terms
from nvidia_transcribe.review_projection import replay_comparisons
from test_recording_review import row, Model, run

ID = {"series": "Threads of Fate - A War Untold (2025)", "key": "threads-of-fate-a-war-untold",
      "source_language": "zh", "method": "episode_filename"}


def test_identity_from_plex_naming_and_season_folder():
    got = sg.identify("/lib/Threads of Fate - A War Untold (2025)/Season 1/"
                      "Threads of Fate - A War Untold (2025) - S01E06 - TBA WEBDL-2160p.mkv", "zh")
    assert got == ID
    folder = sg.identify("/lib/A Will Eternal/Season 4/ep185.mkv", "zh")
    assert folder["key"] == "a-will-eternal" and folder["method"] == "season_folder"
    assert sg.identify("/tmp/authored.wav", "zh") is None
    assert sg.identify("/lib/Show - S01E01.mkv", "auto") is None
    assert sg.identify(None, "zh") is None


def test_operator_glossary_selected_only_by_unique_declared_series(tmp_path):
    (tmp_path / "a.yaml").write_text("series: A Will Eternal\nsource_language: zh\nterms: [x]\n")
    (tmp_path / "b.yaml").write_text("series: A Will Eternal\nsource_language: fr\n")
    (tmp_path / "c.yaml").write_text("title: undeclared\n")
    ident = sg.identify("/lib/A Will Eternal - S04E20 - Episode 185.mkv", "zh")
    assert sg.select_operator_glossary(ident, tmp_path).name == "a.yaml"
    (tmp_path / "d.yaml").write_text("series: a will eternal\nsource_language: zh\n")
    assert sg.select_operator_glossary(ident, tmp_path) is None  # ambiguous
    assert sg.select_operator_glossary(None, tmp_path) is None


def term(source, english, target, *, kind="entity", confidence="supported",
         status="advisory_translation_interpretation"):
    return {"source": source, "english": english, "accepted_target_id": target, "reference_ids": ["x"],
            "status": status, "caption_evidence_ids": [],
            "interpretation": {"kind": kind, "sense": "treasure", "referent": "", "basis": "b",
                               "confidence": confidence, "source_alternative": "", "mentions": []}}


def contract(terms, rows, status="completed"):
    return {"utterances": rows, "translation_review": {"status": status, "discourse_terms": terms}}


def delivered(i, source, english):
    return {"id": f"e{i}", "source_text": source, "translated_text": english, "source_start": 200.0 * i}


def test_harvest_keeps_only_supported_delivered_named_terms():
    rows = [delivered(1, "青石之门在此", "The Stone Gate is here."),
            delivered(2, "交出青石之门", "Hand over the treasure."),
            delivered(3, "他来了", "He came."),
            delivered(4, "城主", "City Lord")]
    terms = [term("青石之门", "Stone Gate", "e1"),
             term("青石之门", "Stone Gate", "e2"),          # not actually delivered there
             term("他", "he", "e3", kind="referent"),
             term("城主", "City Lord", "e4", confidence="tentative")]
    assert sg.harvestable(contract(terms, rows)) == [
        {"source": "青石之门", "english": "Stone Gate", "occurrences": 1, "kind": "entity", "sense": "treasure",
         "source_lines": 2, "spread_s": 200.0, "recurring": True}]
    assert sg.harvestable(contract(terms, rows, status="failed")) == []
    assert sg.harvestable(contract(terms, rows, status="completed_with_errors")) == []
    for status in ("completed_with_deferred_comparisons", "completed_with_deferred_evidence"):
        assert sg.harvestable(contract(terms, rows, status=status)) == sg.harvestable(contract(terms, rows))


def episode_contract(english, n=2):
    rows = [delivered(i, "青石之门", english) for i in range(n)]
    return contract([term("青石之门", english, f"e{i}") for i in range(n)], rows)


def test_accumulation_majority_excludes_own_episode_and_rerun_replaces(tmp_path):
    ep = lambda i: {"id": f"sha{i}", "name": f"ep{i}.mkv"}
    sg.harvest(ID, ep(1), episode_contract("Stone Gate"), tmp_path)
    sg.harvest(ID, ep(2), episode_contract("Sea of Youqiong"), tmp_path)
    sg.harvest(ID, ep(3), episode_contract("Stone Gate"), tmp_path)
    chosen = sg.select(ID, "sha9", tmp_path)
    assert [(t["source"], t["english"]) for t in chosen] == [("青石之门", "Stone Gate")]
    record = chosen[0]
    assert record["status"] == sg.STATUS and record["accepted_target_id"] is None
    assert record["series_support"] == {"episodes": 2, "occurrences": 4,
                                        "alternatives": [{"english": "Sea of Youqiong", "episodes": 1}]}
    # Episode 1 never sees its own contribution: one episode each, tie -> earliest.
    assert sg.select(ID, "sha1", tmp_path)[0]["english"] == "Sea of Youqiong"
    # A rerun replaces the episode's earlier contribution rather than adding to it.
    sg.harvest(ID, ep(3), episode_contract("Sea of Youqiong"), tmp_path)
    assert sg.select(ID, "sha9", tmp_path)[0]["english"] == "Sea of Youqiong"
    data = json.loads(sg._path(ID, tmp_path).read_text())
    assert sorted(data["episodes"]) == ["sha1", "sha2", "sha3"] and data["episodes"]["sha3"]["order"] == 2


def test_single_occurrence_term_is_not_established_but_a_name_is(tmp_path):
    single = episode_contract("Stone Gate", n=1)
    single["translation_review"]["discourse_terms"][0]["interpretation"]["kind"] = "term"
    sg.harvest(ID, {"id": "a", "name": "a"}, single, tmp_path)
    assert sg.select(ID, "b", tmp_path) == []
    sg.harvest(ID, {"id": "a", "name": "a"}, episode_contract("Stone Gate", n=1), tmp_path)
    assert [t["english"] for t in sg.select(ID, "b", tmp_path)] == ["Stone Gate"]


def test_snapshot_is_frozen_for_resume_and_bound_to_identity(tmp_path):
    store, out = tmp_path / "store", tmp_path / "job"
    sg.harvest(ID, {"id": "a", "name": "a"}, episode_contract("Stone Gate"), store)
    episode = {"id": "b", "name": "b.mkv"}
    first = sg.freeze(out, ID, episode, enabled=True, root=store)
    assert [t["english"] for t in first["terms"]] == ["Stone Gate"]
    sg.harvest(ID, {"id": "c", "name": "c"}, episode_contract("Sea of Youqiong", n=5), store)
    assert sg.freeze(out, ID, episode, enabled=True, root=store) == first  # resume reuses
    with pytest.raises(ValueError):
        sg.freeze(out, ID, {"id": "other", "name": "x"}, enabled=True, root=store)
    off = sg.freeze(tmp_path / "off", ID, episode, enabled=False, root=store)
    assert off["terms"] == []
    assert sg.freeze(tmp_path / "none", None, episode, enabled=True, root=store) is None


def test_series_record_projects_by_literal_without_occurrence():
    rec = {"source": "青石之门", "english": "Stone Gate", "reference_ids": [], "accepted_target_id": None,
           "accepted_target_ids": [], "caption_evidence_ids": [], "status": sg.STATUS,
           "interpretation": {"kind": "entity", "sense": "s", "referent": "", "basis": "b",
                              "confidence": "supported", "source_alternative": "", "mentions": []}}
    got = relevant_terms([rec], [{"utterance_id": "event-00001", "source_text": "交出青石之门"}])
    assert len(got) == 1 and got[0]["accepted_target_ids"] == [] and "supporting_contexts" not in got[0]
    assert relevant_terms([rec], [{"utterance_id": "event-00001", "source_text": "无关"}]) == []


def proposal_model():
    return Model(lambda t, p: {"corrected_text": "Hand over the Stone Gate."})


def test_review_receives_advisory_series_terms_and_no_op_is_unchanged(tmp_path):
    rows = [row(0, "交出青石之门", "Hand over the Endless Gate."), row(1, "好", "Fine.")]
    store = tmp_path / "store"
    sg.harvest(ID, {"id": "a", "name": "a"}, episode_contract("Stone Gate"), store)
    terms = sg.select(ID, "self", store)

    base_model = proposal_model()
    out0, rep0 = run([dict(r) for r in rows], base_model, checkpoint_path=tmp_path / "base.json")
    seeded_model = proposal_model()
    cp = tmp_path / "seeded.json"
    out1, rep1 = run([dict(r) for r in rows], seeded_model, checkpoint_path=cp, series_terms=terms)
    assert rep1["status"] == "completed", rep1["errors"]

    proposals = [p for p in seeded_model.calls if "target_utterances" in p]
    seen = proposals[0]["advisory_discourse_terms"]
    assert [(t["source"], t["english"], t["status"]) for t in seen] == [("青石之门", "Stone Gate", sg.STATUS)]
    assert all(not p.get("advisory_discourse_terms") for p in base_model.calls if "target_utterances" in p)
    # The advisory input is part of request identity, and never reported as this episode's accepted term.
    assert rep1["series_glossary"] == {"sha256": sg.digest(terms), "terms": 1}
    assert "series_glossary" not in rep0
    assert all(t.get("status") != sg.STATUS for t in rep1["discourse_terms"])
    assert json.loads(cp.read_text()) != json.loads((tmp_path / "base.json").read_text())
    replay_comparisons({"utterances": out1, "translation_review": rep1, "source_language": "zh"},
                       json.loads(cp.read_text()))

    # No series input: byte-identical checkpoint to an ordinary run.
    again = proposal_model()
    run([dict(r) for r in rows], again, checkpoint_path=tmp_path / "again.json", series_terms=[])
    assert (tmp_path / "again.json").read_bytes() == (tmp_path / "base.json").read_bytes()


@pytest.mark.parametrize("policy", ["auto", "off"])
def test_pipeline_selects_freezes_records_and_accumulates(tmp_path, monkeypatch, policy):
    from dataclasses import replace
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.moss_recording import build_native_recording
    from specialist_fakes import install_mt, pipeline_bindings
    from test_recording_review import config

    store, operator = tmp_path / "store", tmp_path / "operator"
    operator.mkdir()
    (operator / "show.yaml").write_text("series: Show\nsource_language: zh\ncharacters: [Lin (林)]\n")
    monkeypatch.setenv("NEMOVOX_SERIES_GLOSSARY_DIR", str(store))
    monkeypatch.setattr(sg, "operator_root", lambda: operator)
    ident = sg.identify("/lib/Show/Season 1/Show - S01E02 - B.wav", "zh")
    sg.harvest(ident, {"id": "episode-one", "name": "one"}, episode_contract("Stone Gate"), store)

    media = "/lib/Show/Season 1/Show - S01E02 - B.wav"
    recording = build_native_recording({"path": media, "content_sha256": "episode-two"}, "zh", {"model": "local"},
        {"text": "[1][S01]交出青石之门[2][3][S01]好了。[4]", "generated_tokens": 20, "max_new_tokens": 4096,
         "prompt_len": 20, "max_input_tokens": 131072}, 10.0, "audio")
    raw = tmp_path / "recording.contract.json"
    raw.write_text(json.dumps(recording), encoding="utf-8")
    ids = [r["id"] for r in recording["utterances"]]
    install_mt(monkeypatch, dict(zip(ids, ["Hand over the Endless Gate.", "Fine."])))
    client = Model(lambda t, p: {"corrected_text": "Hand over the Stone Gate." if "青石" in t["source_text"]
                                 else "Fine."})
    cfg = pipeline.SubtitlePipelineConfig(source_quality="off", review_evidence="off",
                                          translation_review=config(), series_glossary=policy)
    out = tmp_path / "job"
    pipeline.generate_subtitles(recording_contract_path=raw, output_dir=out,
                                **pipeline_bindings(monkeypatch, client, cfg))
    meta = json.loads((out / "subtitles.metadata.json").read_text())["series_glossary"]
    advisory = [t for p in client.calls if "target_utterances" in p for t in p.get("advisory_discourse_terms", [])]
    stored = json.loads(sg._path(ident, store).read_text())["episodes"]
    if policy == "auto":
        assert meta["operator_glossary"] == "show.yaml" and meta["advisory_terms"] == 1
        assert meta["harvest"]["episode"] == "episode-two" and "episode-two" in stored
        assert [(t["english"], t["status"]) for t in advisory] == [("Stone Gate", sg.STATUS)]
        assert any(p.get("glossary_characters") == ["Lin (林)"] for p in client.calls if "target_utterances" in p)
        snapshot = json.loads((out / sg.SNAPSHOT_NAME).read_text())
        assert snapshot["sha256"] == meta["snapshot_sha256"]
    else:
        assert meta["operator_glossary"] is None and meta["advisory_terms"] == 0 and meta["harvest"] is None
        assert advisory == [] and set(stored) == {"episode-one"}


def test_trivial_variants_share_one_rendering(tmp_path):
    for i, english in enumerate(["the Stone Gate", "Stone Gate", "Stone Gate…"]):
        sg.harvest(ID, {"id": f"e{i}", "name": "x"}, episode_contract(english), tmp_path)
    sg.harvest(ID, {"id": "y", "name": "y"}, episode_contract("Sea of Youqiong"), tmp_path)
    got = sg.select(ID, "self", tmp_path)[0]
    assert got["english"] == "Stone Gate" and got["series_support"]["episodes"] == 3
    assert got["series_support"]["alternatives"] == [{"english": "Sea of Youqiong", "episodes": 1}]


# --- #137 G7: harvest hygiene --------------------------------------------------------

def scene_contract(terms, rows, harmonized=()):
    return {"utterances": rows, "translation_review": {"status": "completed", "discourse_terms": terms,
            "term_consistency": {"harmonized": list(harmonized)}}}


def timed(i, source, english, start):
    return {"id": f"e{i}", "source_text": source, "translated_text": english, "source_start": start}


def test_scene_local_terms_are_stored_but_not_offered_until_they_recur(tmp_path):
    rows = [timed(1, "白马跑了", "The white horse ran.", 900.0), timed(2, "白马回来", "The white horse is back.", 940.0),
            timed(3, "书院里", "In the Academy.", 30.0), timed(4, "回书院", "Back to the Academy.", 1100.0)]
    terms = [term("白马", "white horse", "e1", kind="term"), term("书院", "Academy", "e3", kind="term")]
    harvested = {t["source"]: t for t in sg.harvestable(scene_contract(terms, rows))}
    assert harvested["白马"]["recurring"] is False and harvested["白马"]["spread_s"] == 40.0
    assert harvested["书院"]["recurring"] is True
    sg.harvest(ID, {"id": "a", "name": "a"}, scene_contract(terms, rows), tmp_path)
    assert [t["source"] for t in sg.select(ID, "z", tmp_path)] == ["书院"]
    # A second episode using the same scene term establishes it across episodes.
    sg.harvest(ID, {"id": "b", "name": "b"}, scene_contract(terms, rows), tmp_path)
    assert {t["source"] for t in sg.select(ID, "z", tmp_path)} == {"书院", "白马"}


def test_speaker_labels_are_stripped_from_senses(tmp_path):
    rows = [timed(1, "本大侠来了", "This hero is here.", 0.0), timed(2, "本大侠走了", "This hero left.", 600.0)]
    t = term("本大侠", "This hero", "e1", kind="term")
    t["interpretation"]["sense"] = "S06's boastful self-reference, mocked by S12"
    got = sg.harvestable(scene_contract([t], rows))[0]
    assert got["sense"] == "a speaker's boastful self-reference, mocked by a speaker"
    sg.harvest(ID, {"id": "a", "name": "a"}, scene_contract([t], rows), tmp_path)
    assert "S06" not in sg.select(ID, "z", tmp_path)[0]["interpretation"]["sense"]


def test_harmonized_terms_are_harvested_from_their_delivered_lines():
    rows = [timed(1, "回书院", "Back to the Academy.", 10.0), timed(2, "书院见", "See you at the Academy.", 700.0),
            timed(3, "书院", "the school", 800.0)]
    harvested = sg.harvestable(scene_contract([], rows, harmonized=[
        {"source_term": "书院", "preferred": "Academy", "sense": "the institution S02 attends"},
        {"source_term": "书院", "preferred": "College", "sense": "never delivered"}]))
    assert harvested == [{"source": "书院", "english": "Academy", "occurrences": 2, "kind": "term",
                          "sense": "the institution a speaker attends", "source_lines": 3,
                          "spread_s": 790.0, "recurring": True}]


def test_an_uncapitalized_entity_rendering_takes_the_term_rule(tmp_path):
    phrase = episode_contract("this hero", n=1)
    phrase["translation_review"]["discourse_terms"][0]["interpretation"]["kind"] = "entity"
    sg.harvest(ID, {"id": "a", "name": "a"}, phrase, tmp_path)
    assert sg.select(ID, "b", tmp_path) == []
    sg.harvest(ID, {"id": "c", "name": "c"}, phrase, tmp_path)   # a second episode establishes it
    assert [t["english"] for t in sg.select(ID, "b", tmp_path)] == ["this hero"]
    for name in ("al-Rashid", "Sa-hyō-sama", "Lanling Jin sect"):
        assert sg._CAPITALIZED.search(name)


@pytest.mark.parametrize("english, expected", [
    ("A Lai", "A Lai"), ("An Ran!", "An Ran"),  # names, not articles
    ("a spirit weapon", "spirit weapon"), ("A spirit weapon", "spirit weapon"), ("an Elder", "Elder"),
    ("the Divine Ship", "Divine Ship"), ("The Divine Ship", "Divine Ship")])
def test_only_an_article_is_dropped_from_a_term(english, expected):
    from nvidia_transcribe.series_glossary import surface
    assert surface(english) == expected
