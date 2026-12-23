"""Placement and delivery of translated on-screen signs (#144 J3)."""
import json

import pytest

from nvidia_transcribe import recognition_hints as rh
from nvidia_transcribe import sign_delivery as sd
from nvidia_transcribe import source_track as st
from nvidia_transcribe.delivery_validation import physical_events, render_inventory
from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles
import test_adaptive_presentation as adaptive

SOURCE = {**adaptive.SOURCE, "duration_s": 60.0}

PROFILE = ("She kept the lighthouse on the northern cape, trained by an old clockmaker. "
           "In her second winter she repaired the great lamp while the harbour lay frozen. "
           "Ten years later the shipping company offered her a post inland, and she turned it down. "
           "The lamp still burns every night, and the fishermen set their watches by it.")


def observations():
    return {**adaptive.observations(), "duration_s": 60.0}


def entry(start, end, english, cls="name_caption", cue_id="cue-00001", **kw):
    return {"cue_id": cue_id, "start": start, "end": end, "class": cls, "lines": ["x"], "source": "x",
            "machine_translation": english, "english": english, "status": "reviewed", "deliver": True, **kw}


def doc(*entries):
    return {"schema": "nemovox-sign-translation/v1", "signs": list(entries)}


def contract(*rows):
    return {"source": SOURCE, "source_language": "zh", "target_language": "en", "utterances": [
        {"id": f"e{i}", "source_text": "话", "translated_text": text, "speaker_id": "S01",
         "source_start": a, "source_end": b} for i, (a, b, text) in enumerate(rows)]}


def render(tmp_path, signs, rows=((10, 12, "I am here."),), observed=None, **kw):
    c = contract(*rows)
    out = render_subtitles(c, output_dir=tmp_path, episode_stem="ep", presentation_observations=observed,
                           **({"signs": signs} if signs is not None else {}), **kw)
    files = {f: open(p, "rb").read() for f, p in out["outputs"].items()}
    return c, out, files


def overlap(a, b):
    return a[1] < b[3] and b[1] < a[3] and a[0] < b[2] and b[0] < a[2]


# --- pages ----------------------------------------------------------------------------

def test_short_card_is_one_page():
    assert sd.pages("Harbour Tales II") == ["Harbour Tales II"]


def test_long_profile_is_paged_at_sentence_ends_within_line_limits():
    pages = sd.pages(PROFILE)
    assert len(pages) == 2 and " ".join(pages) == PROFILE
    assert pages[0].endswith(".")
    assert all(len(sd.wrapped(p)) <= sd.SIGN_LINES and max(map(len, sd.wrapped(p))) <= sd.SIGN_CHARS for p in pages)


def test_pages_are_balanced_rather_than_filled():
    text = " ".join(["word"] * 36 + ["tail"] * 4) + "."
    assert len(text) > sd.SIGN_CHARS * sd.SIGN_LINES
    sizes = [len(p) for p in sd.pages(text)]
    assert len(sizes) == 2 and min(sizes) > 0.7 * max(sizes)


def test_a_clause_end_does_not_leave_a_short_page():
    text = ("too vast to measure and too wide to cross, " + "countless ruined worlds and endless rivers " * 2
            + "make up its shape, and countless lost souls and wandering demons dwell upon its body to this day, it is said.")
    sizes = [len(p) for p in sd.pages(text, 42, 3, bracketed=True)]
    assert min(sizes) > 0.7 * max(sizes)


def test_a_page_breaks_at_a_sentence_end_before_an_even_split():
    first = "The first sentence of this card is somewhat longer than the second one, as it names all of the people."
    second = "The second sentence is shorter, and it tells what became of the harbour they left behind."
    assert sd.pages(first + " " + second) == [first, second]


def test_srt_sign_pages_use_the_sign_line_limit(tmp_path):
    _, out, _ = render(tmp_path, doc(entry(20, 28, PROFILE, "profile")))
    rows = out["sign_cues"]["srt"]
    assert len(rows) == 3 and max(len(r["lines"]) for r in rows) <= 3
    assert max(len(x) for r in rows for x in r["lines"]) <= 42
    assert min(r["end"] - r["start"] for r in rows) > 1.5


def test_pages_fill_the_cue_span_in_proportion_to_their_text(tmp_path):
    _, out, _ = render(tmp_path, doc(entry(20.004, 28.006, PROFILE, "profile")))
    shown = out["sign_cues"]["ass"]
    assert [s["page"] for s in shown] == [1, 2] and all(s["pages"] == 2 for s in shown)
    assert shown[0]["start"] >= 20.004 and shown[-1]["end"] <= 28.006 and shown[0]["end"] == shown[1]["start"]


# --- placement ------------------------------------------------------------------------

def test_sign_defaults_to_the_top_and_dialogue_stays_where_it_was(tmp_path):
    _, plain, _ = render(tmp_path / "a", None)
    _, out, files = render(tmp_path / "b", doc(entry(10, 12, "Bluestone Pier")))
    assert out["cue_lineage"] == plain["cue_lineage"] and out["srt_cue_lineage"] == plain["srt_cue_lineage"]
    sign, dialogue = out["sign_cues"]["ass"][0], out["cue_lineage"][0]
    assert sign["bounds"][3] < 1080 * 0.2 and not overlap(sign["bounds"], dialogue["ass_bounds"])
    line = next(x for x in files["ass"].decode().splitlines() if x.startswith("Dialogue") and ",Sign," in x)
    assert r"{\an5\pos(" in line and line.endswith("Bluestone Pier")
    assert "Style: Sign," in files["ass"].decode()


def test_position_tag_moves_the_sign(tmp_path):
    where = {"alignment": 7, "x": 0.1, "y": 0.4}
    _, out, _ = render(tmp_path, doc(entry(20, 22, "Bluestone Pier", position=where)))
    x0, y0, _, _ = out["sign_cues"]["ass"][0]["bounds"]
    assert abs(x0 - 192) <= 2 and abs(y0 - 432) <= 2


def test_sign_yields_to_dialogue_at_its_tagged_position(tmp_path):
    where = {"alignment": 2}
    _, out, _ = render(tmp_path, doc(entry(10, 12, "Bluestone Pier", position=where)))
    sign, dialogue = out["sign_cues"]["ass"][0]["bounds"], out["cue_lineage"][0]["ass_bounds"]
    assert not overlap(sign, dialogue) and sign[3] > 1080 * 0.6


def test_sign_yields_to_a_burned_in_caption(tmp_path):
    band = [0.2, 0.0, 0.8, 0.12]
    seen = {**observations(), "caption_observations": [{"interval_s": [9.0, 13.0], "status": "present",
            "regions": [band], "evidence_sha256": "a" * 64, "method": "test"}]}
    _, out, _ = render(tmp_path, doc(entry(10, 12, "Bluestone Pier")), observed=seen)
    assert out["sign_cues"]["ass"][0]["bounds"][1] >= 0.12 * 1080


def test_concurrent_signs_do_not_overlap(tmp_path):
    _, out, _ = render(tmp_path, doc(entry(20, 23, "Bluestone Pier"), entry(21, 24, "North Gate", cue_id="cue-00002")))
    a, b = out["sign_cues"]["ass"]
    assert not overlap(a["bounds"], b["bounds"])


def test_sign_without_free_space_is_withheld_from_ass_but_kept_in_srt(tmp_path):
    seen = {**observations(), "caption_observations": [{"interval_s": [9.0, 13.0], "status": "present",
            "regions": [[0.0, 0.0, 1.0, 1.0]], "evidence_sha256": "a" * 64, "method": "test"}]}
    _, out, _ = render(tmp_path, doc(entry(20, 22, "Free"), entry(10, 12, "Bluestone Pier", cue_id="cue-00002")),
                       observed=seen)
    assert [s["text"] for s in out["sign_cues"]["ass"]] == ["Free"]
    assert out["sign_cues"]["withheld"] == [{"cue_id": "cue-00002", "format": "ass",
                                             "reason": "no_free_region"}]
    assert len(out["sign_cues"]["srt"]) == 2


@pytest.mark.parametrize("layout", ["standard", "raised_main"])
def test_explicit_layouts_keep_signs_clear_of_every_lane(tmp_path, layout):
    rows = ((10, 14, "First speaker talks."), (10.5, 14, "Second speaker talks."))
    _, out, _ = render(tmp_path, doc(entry(10, 14, "Bluestone Pier")), rows, config=SubtitleConfig(ass_layout=layout))
    assert {r["lane"] for r in out["cue_lineage"]} == {0, 1}
    assert out["sign_cues"]["ass"][0]["bounds"][1] > 42 + 2 * 52


# --- delivery -------------------------------------------------------------------------

def test_srt_signs_are_bracketed_and_in_time_order(tmp_path):
    rows = ((10, 12, "I am here."), (30, 32, "Let us go."))
    _, out, files = render(tmp_path, doc(entry(20, 22, "Bluestone Pier")), rows)
    assert [e[6] for e in physical_events(files["srt"], "srt")] == ["I am here.", "[Bluestone Pier]", "Let us go."]
    assert out["sign_cues"]["srt"][0]["index"] == 2


def test_undelivered_entries_are_reported_not_rendered(tmp_path):
    _, out, files = render(tmp_path, doc(entry(20, 22, "Shown"),
        entry(30, 32, "Follow us", "name_caption", "cue-00002", deliver=False),
        {**entry(40, 42, None, cue_id="cue-00003"), "status": "unavailable", "deliver": False}))
    assert b"Follow us" not in files["srt"] + files["ass"]
    assert [(w["cue_id"], w["reason"]) for w in out["sign_cues"]["withheld"]] == [
        ("cue-00002", "promotion"), ("cue-00003", "unavailable")]


def test_signs_can_be_limited_to_ass(tmp_path):
    _, out, files = render(tmp_path, doc(entry(20, 22, "Bluestone Pier")), sign_formats=("ass",))
    assert b"Bluestone Pier" in files["ass"] and b"Bluestone Pier" not in files["srt"]
    assert out["sign_cues"]["srt"] == []


def test_no_signs_is_an_exact_no_op(tmp_path):
    _, plain, a = render(tmp_path / "a", None)
    _, empty, b = render(tmp_path / "b", doc())
    assert a == b and "sign_cues" not in plain and "sign_cues" not in empty


def test_sidecars_carry_the_signs(tmp_path):
    _, out, files = render(tmp_path / "out", doc(entry(20, 22, "Bluestone Pier")), sidecar_dir=tmp_path / "side")
    for fmt, path in out["sidecars"].items():
        assert open(path, "rb").read() == files[fmt]
    assert set(out["sidecars"]) == {"srt", "ass"}


def inventory(c, out, files):
    metadata = json.loads(json.dumps({**out, "files": out["outputs"], "subtitles": out["stats"]}))
    return render_inventory(c, metadata, files)


def test_stripping_signs_restores_the_dialogue_bytes(tmp_path):
    _, _, plain = render(tmp_path / "a", None)
    c, out, files = render(tmp_path / "b", doc(entry(9, 11, "Bluestone Pier"), entry(20, 28, PROFILE, "profile", "cue-2")))
    for fmt in ("srt", "ass"):
        assert files[fmt] != plain[fmt]
        assert sd.without_signs(files[fmt], fmt, out["sign_cues"]) == plain[fmt]
    result = inventory(c, out, files)
    assert {v["state"] for v in result["formats"].values()} == {"physical_events_reconciled"}


@pytest.mark.parametrize("fmt", ["srt", "ass"])
def test_altered_or_unreported_sign_fails_reconciliation(tmp_path, fmt):
    c, out, files = render(tmp_path, doc(entry(20, 22, "Bluestone Pier")))
    inventory(c, out, files)
    with pytest.raises(ValueError):
        inventory(c, out, {**files, fmt: files[fmt].replace(b"Bluestone Pier", b"Limestone Pier")})
    with pytest.raises(ValueError):
        inventory(c, {k: v for k, v in out.items() if k != "sign_cues"}, files)


# --- track position -------------------------------------------------------------------

def test_track_position_tags_reach_the_sign_record(monkeypatch):
    srt = ("1\n00:00:01,000 --> 00:00:02,000\n<font size=\"5\">{\\an4}(左边)</font>\n\n"
           "2\n00:00:03,000 --> 00:00:04,000\n(定位)\n\n3\n00:00:05,000 --> 00:00:06,000\n(普通)\n\n")
    ass = ("[Script Info]\nPlayResX: 1000\nPlayResY: 500\n[Events]\n"
           "Dialogue: 0,0:00:03.00,0:00:04.00,Default,,0,0,0,,{\\pos(250,100)}(定位)\n")
    monkeypatch.setattr(rh.subprocess, "check_output",
                        lambda args, **k: (ass if args[args.index("-f") + 1] == "ass" else srt).encode())
    cues = rh.read_track("m.mkv", {"stream_index": 3, "codec": "ass"})
    assert [c.get("position") for c in cues] == [{"alignment": 4}, {"alignment": 2, "x": 0.25, "y": 0.2}, None]
    record = st.signs(cues, "zh", duration_s=100.0, alignment_sha256="a" * 64)
    assert record["signs"][1]["position"] == {"alignment": 2, "x": 0.25, "y": 0.2}
    assert "position" not in record["signs"][2]


def test_unreadable_position_stream_is_not_fatal(monkeypatch):
    def output(args, **k):
        if args[args.index("-f") + 1] == "ass":
            raise OSError("gone")
        return "1\n00:00:03,000 --> 00:00:04,000\n(定位)\n\n".encode()
    monkeypatch.setattr(rh.subprocess, "check_output", output)
    assert "position" not in rh.read_track("m.mkv", {"stream_index": 3, "codec": "ass"})[0]


# --- pipeline -------------------------------------------------------------------------

def test_pipeline_renders_signs_and_rerenders_them_offline(tmp_path, monkeypatch):
    from dataclasses import replace
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from test_sign_translation import job
    from test_source_track_signs import card
    out, meta, _, _ = job(tmp_path, monkeypatch, [card(50, 53, "林青石")])
    assert [s["text"] for s in meta["sign_cues"]["ass"]] == ["English s01"]
    before = {f: open(meta["files"][f], "rb").read() for f in ("srt", "ass")}
    cfg = pipeline.SubtitlePipelineConfig(re_render_only=True, episode_stem=meta["episode_stem"])
    again = pipeline.generate_subtitles(output_dir=out, config=cfg)
    assert again["sign_cues"] == meta["sign_cues"] and again["signs"] == meta["signs"]
    assert {f: open(again["files"][f], "rb").read() for f in ("srt", "ass")} == before
    off = pipeline.generate_subtitles(output_dir=out, config=replace(cfg, signs="off"))
    assert "sign_cues" not in off and b"English s01" not in open(off["files"]["srt"], "rb").read()


def test_signs_off_adds_no_request(tmp_path, monkeypatch):
    from test_sign_translation import job
    from test_source_track_signs import card
    out, meta, mt_calls, client = job(tmp_path, monkeypatch, [card(50, 53, "林青石")], signs="off")
    assert client.calls == [] and not any("sign-" in i["id"] for c in mt_calls for i in c)
    assert "signs" not in meta and "sign_cues" not in meta


def test_episode_without_cards_is_identical_with_signs_on_and_off(tmp_path, monkeypatch):
    from test_sign_translation import job
    results = []
    for policy in ("auto", "off"):
        out, meta, mt_calls, client = job(tmp_path / policy, monkeypatch, [], signs=policy)
        contract = json.loads((out / "translated.contract.json").read_text())
        assert not {"signs", "sign_cues"} & set(meta) and not list(out.glob("source-track.signs*"))
        results.append((mt_calls, client.calls, contract["utterances"],
                        [open(meta["files"][f], "rb").read() for f in ("srt", "ass")]))
    assert results[0] == results[1]


def test_changed_sign_record_is_not_rerendered(tmp_path, monkeypatch):
    from nvidia_transcribe import sign_translation as sn, subtitle_pipeline as pipeline
    from test_sign_translation import job
    from test_source_track_signs import card
    out, meta, _, _ = job(tmp_path, monkeypatch, [card(50, 53, "林青石")])
    record = json.loads((out / st.SIGNS_NAME).read_text())
    record["signs"][0]["text"] = "别的"
    (out / st.SIGNS_NAME).write_text(json.dumps(record))
    with pytest.raises(ValueError, match="sign"):
        pipeline.generate_subtitles(output_dir=out, config=pipeline.SubtitlePipelineConfig(re_render_only=True))


def test_reconciled_selection_geometry_ignores_signs(tmp_path):
    from nvidia_transcribe.physical_authority import geometry_identity
    from nvidia_transcribe.pressure_delivery import physical_snapshot

    def geometry(folder, signs):
        c, out, files = render(folder, signs)
        return geometry_identity(physical_snapshot(c, {**out, "files": out["outputs"], "subtitles": out["stats"]}, files))
    assert geometry(tmp_path / "a", doc(entry(10, 12, "Bluestone Pier"))) == geometry(tmp_path / "b", None)


@pytest.mark.parametrize("args, policy", [([], "auto"), (["--signs", "ass"], "ass"), (["--signs", "off"], "off")])
def test_cli_sign_policy_reaches_the_pipeline(tmp_path, monkeypatch, args, policy):
    from nvidia_transcribe import cli
    seen = {}

    def generate(*a, config, **kw):
        seen["signs"] = config.signs
        raise RuntimeError("stop")
    monkeypatch.setattr(cli, "generate_subtitles", generate)
    try:
        cli.main(["generate-subtitles", "--re-render", "--output-dir", str(tmp_path), *args])
    except RuntimeError:
        pass
    assert seen == {"signs": policy}


# --- text in the picture (J4 revision) ---------------------------------------------------

def picture(*regions):
    return {"picture_text": {"times_s": [21.0], "regions": [list(r) for r in regions]}}


def test_sign_avoids_the_cards_own_text_in_the_picture(tmp_path):
    _, out, _ = render(tmp_path, doc(entry(20, 24, "Bluestone Pier", **picture([0.2, 0.03, 0.8, 0.6]))))
    row = out["sign_cues"]["ass"][0]
    assert row["bounds"][1] >= 0.6 * 1080 and "over_picture_text" not in row


def test_a_sign_is_not_squeezed_between_the_lines_of_a_text_block(tmp_path):
    lines = picture([0.2, 0.09, 0.8, 0.14], [0.2, 0.25, 0.8, 0.3], [0.2, 0.31, 0.8, 0.36])
    _, out, _ = render(tmp_path, doc(entry(20, 24, "Bluestone Pier " * 7, **lines)))
    assert out["sign_cues"]["ass"][0]["bounds"][1] >= 0.36 * 1080


def test_a_sampled_card_may_use_the_lower_frame(tmp_path):
    _, out, _ = render(tmp_path, doc(entry(20, 24, "Bluestone Pier", **picture([0.2, 0.0, 0.8, 0.86]))))
    assert out["sign_cues"]["ass"][0]["bounds"][1] >= 0.86 * 1080


def test_picture_text_beside_the_sign_does_not_move_it(tmp_path):
    _, out, _ = render(tmp_path, doc(entry(20, 24, "Bluestone Pier", **picture([0.0, 0.0, 0.1, 0.9]))))
    assert out["sign_cues"]["ass"][0]["moved_px"] == 0


def test_a_picture_full_of_text_keeps_the_sign_where_it_covers_least(tmp_path):
    full = picture([0.1, 0.0, 0.9, 0.7], [0.1, 0.74, 0.9, 1.0])
    _, out, _ = render(tmp_path, doc(entry(20, 24, "Bluestone Pier", **full)))
    row = out["sign_cues"]["ass"][0]
    assert row["over_picture_text"] is True and 0.68 * 1080 < row["bounds"][1] < 0.74 * 1080


def text_frame(rows, w=480, h=270):
    raw = bytearray([20]) * (w * h)
    for top in rows:
        for y in range(top, top + 8):
            for x in range(120, 300, 4):
                raw[y * w + x] = 255
    return bytes(raw)


def test_text_is_found_anywhere_in_the_frame():
    from nvidia_transcribe import presentation as p
    frame = text_frame([30, 50, 230])
    found = p.frame_text(frame, 480, 270)
    assert [round(b[1] * 270) for b in found] == [27, 47, 227]
    assert len(p.observe_frame(frame, 480, 270)["caption_candidates"]) == 1


def test_card_picture_text_is_sampled_within_the_card(monkeypatch):
    from nvidia_transcribe import presentation as p
    times = []
    monkeypatch.setattr(p, "verify_media_source", lambda *a: None)
    monkeypatch.setattr(p, "_card_frame", lambda path, t: times.append(t) or (text_frame([30]), 480, 270))
    found = p.observe_card_text("m.mkv", SOURCE, [("cue-1", 10.0, 14.0)])
    assert len(times) == 3 and all(10 < t < 14 for t in times)
    assert all(b[1] * 270 <= 30 and b[3] * 270 < 50 for b in found["cue-1"]["regions"])
    monkeypatch.setattr(p, "_card_frame", lambda path, t: None)
    assert p.observe_card_text("m.mkv", SOURCE, [("cue-1", 10.0, 14.0)]) == {}


def test_dark_writing_on_a_light_card_is_found(monkeypatch):
    from nvidia_transcribe import presentation as p
    light = bytearray([230]) * (480 * 270)
    for y in range(200, 208):
        for x in range(120, 300, 14):  # wide light gaps are not bright strokes
            light[y * 480 + x] = 10
    monkeypatch.setattr(p, "verify_media_source", lambda *a: None)
    monkeypatch.setattr(p, "_card_frame", lambda path, t: (bytes(light), 480, 270))
    region, = p.observe_card_text("m.mkv", SOURCE, [("cue-1", 10.0, 14.0)])["cue-1"]["regions"]
    assert region[1] * 270 <= 200 and region[3] * 270 >= 207


def test_small_text_survives_card_sampling(tmp_path):
    import subprocess
    from nvidia_transcribe import presentation as p
    w, h = 1920, 832
    raw = bytearray([60]) * (w * h)
    for y in range(600, 620):
        for x in range(500, 1000, 6):
            raw[y * w + x:y * w + x + 2] = b"\xff\xff"
    media = tmp_path / "card.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", "1",
                    "-i", "-", "-c:v", "ffv1", str(media)], input=bytes(raw) * 2, check=True)
    frame = p._card_frame(media, 0.0)
    assert any(b[1] * h <= 605 and b[3] * h >= 615 for b in p.frame_text(*frame))


def test_text_regions_do_not_depend_on_the_sampling_width():
    from nvidia_transcribe import presentation as p
    small = text_frame([30])
    double = b"".join(row * 2 for y in range(270) for row in [
        bytes(v for g in small[y * 480:(y + 1) * 480] for v in (g, g))])
    (a,), (b,) = p.frame_text(small, 480, 270), p.frame_text(double, 960, 540)
    assert all(abs(x - y) <= 1 / 270 for x, y in zip(a, b))
