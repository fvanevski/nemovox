"""Adaptive placement invariants, independent of original episode content."""
from pathlib import Path
import subprocess
import ctypes.util
import json

import pytest

from nvidia_transcribe import presentation as p
from nvidia_transcribe.subtitles import SubtitleConfig, SubtitleCue, render_subtitles, format_ass
from scripts.evaluate_display_schedule import events, metrics


SOURCE = {"fingerprint_sha256":"a"*64,"duration_s":30.}


def observations(picture=None, bands=(), cuts=()):
    return {"schema":p.SCHEMA,"media_fingerprint_sha256":SOURCE["fingerprint_sha256"],
            "duration_s":30.,"frame_size":[1920,1080],"active_picture":picture,
            "samples":[{"time_s":10.,"active_picture":picture,"caption_candidates":list(bands)}],
            "known_scene_boundaries_s":list(cuts),"status":"sampled","caption_status":"unknown"}


def cue(order,start,end,text="A measured line.",raw_end=None):
    return SubtitleCue(str(order),start,end,text,"A",raw_start=start,
                       raw_end=end if raw_end is None else raw_end,display_order=order)


def fixed_measurement(monkeypatch):
    monkeypatch.setattr(p,"measure_blocks",
                        lambda cues,cfg: ({c.display_order:(-100,-40,100,40) for c in cues},1))


def test_sampled_geometry_and_caption_candidates_are_distinct():
    w,h = 200,100
    raw = bytearray(w*h)
    for y in range(12,88):
        raw[y*w:(y+1)*w] = bytes([100])*w
    for y in range(91,95):
        for x in range(65,135,3):
            raw[y*w+x]=255
    frame = p.observe_frame(bytes(raw),w,h)
    assert frame["active_picture"] == [0.,.12,1.,.88]
    assert frame["caption_candidates"]
    assert p.observe_frame(bytes(w*h),w,h)["active_picture"] is None


def test_observations_reject_cross_recording_and_invalid_bounds():
    doc = observations([0,.12,1,.87])
    assert p.admit_observations(doc,SOURCE) == doc
    with pytest.raises(ValueError,match="identity"):
        p.admit_observations(doc,{**SOURCE,"fingerprint_sha256":"b"*64})
    with pytest.raises(ValueError,match="region"):
        p.admit_observations({**doc,"active_picture":[0,.9,1,.2]},SOURCE)
    with pytest.raises(ValueError,match="scene"):
        p.admit_observations({**doc,"known_scene_boundaries_s":[31.]},SOURCE)


def test_usable_bottom_bar_not_invalidated_by_candidate_inside_picture(monkeypatch):
    fixed_measurement(monkeypatch)
    doc=observations([0,.12,1,.87],bands=[[.2,.74,.8,.79]])
    displayed,overflow,report=p.place_ass([cue(0,1,3)],SubtitleConfig(),doc)
    assert report["status"]=="measured" and not overflow
    assert displayed[0].ass_bounds[1] >= .87*1080
    assert displayed[0].ass_bounds[3] < 1080


def test_overlapping_dialogue_keeps_the_earlier_line_in_place_and_stacks_the_next_above(monkeypatch):
    fixed_measurement(monkeypatch)
    doc=observations([0,.12,1,.87])
    a,b=cue(0,1,4,raw_end=2),cue(1,2.5,5)
    b.lane=1
    displayed,overflow,_=p.place_ass([a,b],SubtitleConfig(),doc)
    assert not overflow and len(displayed)==2
    assert b.ass_bounds[3] < a.ass_bounds[1]
    # A chain alternates two slots: the third line returns to the floor.
    a,b,c=cue(0,1,4,raw_end=2),cue(1,2.5,6),cue(2,4.5,7)
    b.lane=1
    displayed,overflow,_=p.place_ass([a,b,c],SubtitleConfig(),doc)
    assert not overflow and c.ass_bounds == a.ass_bounds and b.ass_bounds[3] < c.ass_bounds[1]
    assert a.start==1 and b.start==2.5
    assert r"\an5\pos(" in format_ass(displayed)


def test_full_frame_and_unknown_reserve_caption_space(monkeypatch):
    fixed_measurement(monkeypatch)
    for doc in (None,observations([0,0,1,1],bands=[[.2,.89,.8,.95]])):
        shown,overflow,_=p.place_ass([cue(0,1,3)],SubtitleConfig(),doc)
        assert not overflow and shown[0].ass_bounds[3] <= int(.84*1080)


def test_known_scene_boundary_only_clamps_padding():
    a=cue(0,1,5,raw_end=2)
    b=cue(1,1,5,raw_end=4)
    p.constrain_scene_padding([a,b],observations(cuts=[3.]))
    assert a.end==3 and b.end==5


def test_manual_layout_bypasses_native_measurement(tmp_path,monkeypatch):
    def forbidden(*args):
        pytest.fail("Manual override entered adaptive measurement")
    monkeypatch.setattr(p,"measure_blocks",forbidden)
    contract={"source":SOURCE,"utterances":[{"id":"one","source_start":1.,"source_end":3.,
                                            "translated_text":"Keep the selected wording."}]}
    for layout,margin in (("standard",42),("raised_main",150)):
        res=render_subtitles(contract,output_dir=tmp_path/layout,episode_stem="sample",
                             config=SubtitleConfig(ass_layout=layout))
        ass=Path(res["outputs"]["ass"]).read_text()
        assert r"\pos(" not in ass and f",2,54,54,{margin},1" in ass
        assert res["presentation"]["status"]=="manual_override"


def test_native_measurement_or_explicit_unavailable_fallback(tmp_path):
    contract={"source":SOURCE,"utterances":[{"id":"one","source_start":1.,"source_end":3.,
                                            "translated_text":"Keep the selected wording."}]}
    res=render_subtitles(contract,output_dir=tmp_path,episode_stem="sample",
                         presentation_observations=observations([0,.12,1,.87]))
    if ctypes.util.find_library("ass"):
        assert res["presentation"]["status"]=="measured"
        row=res["cue_lineage"][0]
        assert row["ass_position"] and row["ass_bounds"]
        assert row["ass_bounds"][1] >= .87*1080
        assert r"\pos(" in Path(res["outputs"]["ass"]).read_text()
    else:
        assert res["presentation"]["status"]=="measurement_unavailable"
        assert res["presentation"]["effective_layout"]=="raised_main"


def test_metrics_use_exact_emitted_thresholds_and_ignore_position_tags(tmp_path):
    path=tmp_path/"test.ass"
    path.write_text(r"Dialogue: 0,0:00:01.00,0:00:02.20,Main,A,0,0,0,,{\an5\pos(960,950)}123456789012345678901234"+"\n")
    report=metrics(events(path,"ass"),"ass")
    assert report["above_20_cps"]==0 and report["under_1_2s"]==0
    assert report["max_cps"]==20.


def test_full_content_identity_and_confirmed_absence_are_distinct(monkeypatch):
    doc=observations([0,0,1,1])
    native={**SOURCE,"content_sha256":"b"*64}
    with pytest.raises(ValueError,match="identity"):
        p.admit_observations(doc,native)
    doc["media_content_sha256"]=native["content_sha256"]
    doc["caption_observations"]=[{"interval_s":[0.,5.],"status":"absent","regions":[],
                                  "evidence_sha256":"c"*64,"method":"synthetic caption-free control"}]
    p.admit_observations(doc,native)
    fixed_measurement(monkeypatch)
    shown,_,_=p.place_ass([cue(0,1,3),cue(1,10,12)],SubtitleConfig(),doc)
    assert shown[0].ass_bounds[3]>int(.84*1080)
    assert shown[1].ass_bounds[3]<=int(.84*1080)


def test_frame_presence_defeats_conflicting_absence_without_invented_region(monkeypatch):
    from nvidia_transcribe.caption_context import merge_frame_observations
    source={**SOURCE,"content_sha256":"b"*64}
    doc={**observations(),"media_content_sha256":source["content_sha256"],"video_stream_index":0,
         "caption_observations":[{"interval_s":[1,5],"status":"absent","regions":[],
                                  "evidence_sha256":"c"*64,"method":"explicit observation"}]}
    obs={"kind":"visual","status":"observed","provider":{"media_sha256":source["content_sha256"],
           "source_language":"zh"},"visual_stream":{"selector":"0:V:0","container_index":0},
         "observation_sha256":"d"*64,"frames":[{"id":"f","requested_seek_s":2,"sha256":"e"*64}],
         "visible_text":[{"caption_id":"visible-a","text_kind":"dialogue_caption",
                          "source_language_match":True,"frame_ids":["f"]}]}
    from nvidia_transcribe.review_execution import visual_digest
    obs["observation_sha256"]=visual_digest(obs)
    assert merge_frame_observations(doc,[{**obs,"observation_sha256":"0"*64}],source)==doc
    merged=merge_frame_observations(doc,[obs],source)
    assert p.admit_observations(merged,source)==merged
    assert merged["caption_frame_observations"][0]["status"]=="present"
    assert merged["samples"]==doc["samples"] and merged["caption_observations"]==doc["caption_observations"]
    assert merge_frame_observations(merged,[obs],source)==merged
    available,_=p._regions(SubtitleConfig(),doc,1,3)
    conflicting,_=p._regions(SubtitleConfig(),merged,1,3)
    assert max(y for _,y in conflicting)<max(y for _,y in available)
    with pytest.raises(ValueError,match="caption frame"):
        p.admit_observations({**merged,"video_stream_index":1},source)


def test_measured_style_matches_probe_not_incidental_lane():
    a = cue(0, 1, 3)
    b = cue(1, 2, 4)
    b.lane = 1
    a.ass_position, b.ass_position = (960, 800), (960, 900)
    positioned = [line for line in format_ass([a,b]).splitlines()
                  if line.startswith("Dialogue: ")]
    assert all(",Main," in line for line in positioned)
    assert positioned[1].startswith("Dialogue: 1,")
    b.ass_position = None
    assert ",Top," in format_ass([b])


def sampled(samples, duration=1200.0, picture=(0., 0., 1., 1.)):
    return {"duration_s": duration, "active_picture": list(picture), "requested_sample_count": 24,
            "samples": [{"time_s": t, "caption_candidates": [list(b)]} for t, b in samples],
            "caption_observations": []}


CFG = SubtitleConfig(play_res=(1920, 1080))
CREDIT = (.3, .74, .7, .80)   # leaves too little room below it at the .84 reserve
LOWER = (.3, .89, .7, .97)    # a dialogue caption band below the reserve
LYRIC_IN_BAR = (.3, .885, .7, .94)


def test_isolated_far_candidate_no_longer_reserves_for_unrelated_cues():
    doc = sampled([(1150.0, CREDIT), (1158.0, CREDIT)])  # sampling spacing 50 s
    regions = p._regions(CFG, doc, 10, 12)[0]
    assert regions[0] == (13, 907)  # unconstrained conservative lower reserve
    near = p._regions(CFG, doc, 1110, 1112)[0]
    assert max(hi for lo, hi in near if hi - lo >= 52) < 907  # still reserved nearby

def test_persistent_band_reserves_everywhere_but_a_short_burst_does_not():
    persistent = sampled([(100.0, CREDIT), (400.0, CREDIT), (900.0, CREDIT)])
    assert max(hi for lo, hi in p._regions(CFG, persistent, 650, 652)[0] if hi - lo >= 52) < 907
    burst = sampled([(100.0, CREDIT), (150.0, CREDIT)])  # within two spacings: one transient regime
    assert p._regions(CFG, burst, 650, 652)[0][0] == (13, 907)


def test_lyric_in_letterbox_bar_only_blocks_the_bar_near_it():
    doc = sampled([(160.0, LYRIC_IN_BAR), (166.0, LYRIC_IN_BAR)], picture=(0., .126, 1., .874))
    far = p._regions(CFG, doc, 600, 602)[0]
    assert far[0][0] >= 944  # bottom letterbox bar is available again
    near = p._regions(CFG, doc, 150, 152)[0]
    assert all(hi <= 944 or lo >= 1016 for lo, hi in near)  # the sampled lyric band stays reserved

def test_occurrence_targets_pair_onset_and_midpoint_and_are_evenly_capped():
    # 0.2 s after a kept onset shares it; 0.5 s later is its own occurrence.
    assert p._occurrence_targets([(0, 2), (0.2, 2.5), (0.5, 3), (10, 12), (-1, 3), (5, 4)], 100) == [
        (0, 1.0), (0.5, 1.75), (10, 11.0)]
    many = p._occurrence_targets([(i, i + 1) for i in range(1000)], 2000, limit=10)
    assert len(many) == 10 and many[0] == (0, 0.5) and many[-1] == (999, 999.5)


def test_scene_cuts_reads_ffmpeg_scene_metadata():
    meta = ("frame:0 pts:0 pts_time:0\nlavfi.scene_score=0.000000\n"
            "frame:1 pts:40 pts_time:0.04\nlavfi.scene_score=0.010000\n"
            "frame:2 pts:80 pts_time:0.08\nlavfi.scene_score=0.420000\n"
            "frame:3 pts:120 pts_time:0.12\nlavfi.scene_score=0.300000\n")
    assert p.scene_cuts(meta, 10.0) == ([10.0, 10.04, 10.08, 10.12], [10.08])


def with_targeted(doc, targeted, onset=(), held=()):
    return {**doc, "targeted_samples": [{"time_s": t, "onset_s": t - .5, "window_s": [t - .85, t - .45],
                                         "frame_interval_s": .04, "cuts_s": [],
                                         "caption_candidates": [list(b) for b in bands],
                                         "onset_frame": {"time_s": t - .45,
                                                         "caption_candidates": [list(b) for b in (*onset, *held)],
                                                         "held_candidates": [list(b) for b in held]}}
                                        for t, bands in targeted]}


def test_targeted_sample_is_direct_evidence_for_its_interval():
    # Uniform samples 20 s away saw a credit; the targeted sample during the
    # cue saw nothing there: direct evidence governs, so the floor is free.
    credit = sampled([(30.0, CREDIT), (36.0, CREDIT)])
    doc = with_targeted(credit, [(11.0, [])])
    assert p._regions(CFG, doc, 10, 12)[0][0] == (13, 907)
    # Targeted samples that see a recurring credit during the cue reserve it.
    seen = with_targeted(sampled([]), [(11.0, [CREDIT]), (17.0, [CREDIT])])
    assert max(hi for lo, hi in p._regions(CFG, seen, 10, 12)[0] if hi - lo >= 52) < 907
    # Without a targeted sample the uniform spacing rule still applies.
    assert max(hi for lo, hi in p._regions(CFG, credit, 10, 12)[0] if hi - lo >= 52) < 907


def test_an_unconfirmed_band_seen_once_does_not_displace_cues():
    # Drawn graphics: one sample, no recurrence, no caption read.
    once = with_targeted(sampled([]), [(11.0, [CREDIT])])
    assert p._regions(CFG, once, 10, 12)[0][0] == (13, 907)
    # Recurrence too far away is not persistence.
    distant = with_targeted(sampled([]), [(11.0, [CREDIT]), (11.0 + p.NEIGHBOUR_S + 1, [CREDIT])])
    assert p._regions(CFG, distant, 10, 12)[0][0] == (13, 907)
    # A different height elsewhere does not confirm it.
    other = with_targeted(sampled([]), [(11.0, [CREDIT]), (15.0, [LOWER])])
    assert p._regions(CFG, other, 10, 12)[0][0] == (13, 907)
    # A caption read that saw a caption at the sample confirms it.
    read = {**once, "caption_frame_observations": [{"time_s": 11.4, "status": "present"}]}
    assert max(hi for lo, hi in p._regions(CFG, read, 10, 12)[0] if hi - lo >= 52) < 907
    absent = {**once, "caption_frame_observations": [{"time_s": 11.4, "status": "absent"}]}
    assert p._regions(CFG, absent, 10, 12)[0][0] == (13, 907)

def test_persistence_is_judged_on_uniform_samples_only():
    # Dense targeted samples through a long lyric sequence are not a persistent band.
    doc = with_targeted(sampled([]), [(t, [CREDIT]) for t in range(100, 400, 10)])
    assert p._regions(CFG, doc, 650, 652)[0][0] == (13, 907)


def window(**kw):
    return {"time_s": 6.0, "onset_s": 5.0, "window_s": [4.65, 5.05], "frame_interval_s": .04,
            "cuts_s": [4.9], "caption_candidates": [[.3, .9, .7, .95]],
            "onset_frame": {"time_s": 5.05, "caption_candidates": [[.3, .6, .7, .7]],
                            "held_candidates": [[.3, .6, .7, .7]]}, **kw}


def test_targeted_onset_windows_are_admitted_and_validated():
    doc = {**observations(cuts=[4.9]), "targeted_samples": [window()]}
    assert p.admit_observations(doc, SOURCE) is doc
    # Known scene boundaries are exactly the cuts the windows observed.
    for cuts in ([], [4.9, 7.0], [7.0]):
        with pytest.raises(ValueError, match="scene boundaries"):
            p.admit_observations({**doc, "known_scene_boundaries_s": cuts}, SOURCE)
    for bad in ({"time_s": 99.}, {"cuts_s": [5.5]}, {"cuts_s": [5.0, 4.9]}, {"window_s": [5.05, 4.65]},
                {"frame_interval_s": 0}, {"onset_s": None}, {"time_s": 4.6},
                {"onset_frame": None}, {"onset_frame": {"time_s": 5.5, "caption_candidates": [], "held_candidates": []}},
                {"onset_frame": {"time_s": 5.0, "caption_candidates": [], "held_candidates": [[.3, .6, .7, .7]]}},
                {"onset_frame": {"time_s": 5.0, "caption_candidates": [[.3, .6, .7, 1.2]], "held_candidates": []}}):
        with pytest.raises(ValueError):
            sample = window(**bad)
            cuts = sorted(set(sample.get("cuts_s") or [])) if isinstance(sample.get("cuts_s"), list) else []
            p.admit_observations({**doc, "targeted_samples": [sample],
                                  "known_scene_boundaries_s": [t for t in cuts if 0 < t < 10]}, SOURCE)


def test_detector_accepts_a_short_caption():
    w, h = 480, 200
    frame = bytearray([40] * (w * h))
    # Two glyph-like bright blocks with dark outlines, ~20 px wide in total.
    for y in range(170, 182):
        for x in list(range(230, 238)) + list(range(242, 250)):
            frame[y * w + x] = 230 if (x + y) % 3 else 60
    assert p.observe_frame(bytes(frame), w, h)["caption_candidates"]


def test_two_distant_matches_are_not_a_persistent_band():
    # An opening title and an end credit in a similar band: not persistence.
    distant = sampled([(30.0, CREDIT), (1170.0, CREDIT)])
    assert p._regions(CFG, distant, 650, 652)[0][0] == (13, 907)


def test_acquisition_drops_a_window_that_admission_would_reject():
    assert p._valid_window(window(), 30.)
    # No frame reaching the onset (low-rate source): the window ends before it.
    assert not p._valid_window(window(window_s=[3.0, 3.9]), 30.)
    assert not p._valid_window(window(window_s=[-.02, 5.05]), 30.)
    assert not p._valid_window(window(time_s=31.), 30.)


def _frame(draw, width=480, height=270):
    px = bytearray([60]) * (width * height)
    def put(x, y, v):
        px[y * width + x] = v
    draw(put, width, height)
    return bytes(px), width, height


def _glyphs(put, width, height, y0=225, h=14, x0=180, count=12):
    # Short vertical strokes with dark outlines: what burned-in text looks like.
    for i in range(count):
        x = x0 + i * 10
        for y in range(y0, y0 + h):
            put(x - 1, y, 20); put(x + 2, y, 20)
            put(x, y, 235); put(x + 1, y, 235)
        for dx in range(-1, 5):
            put(x + dx, y0 + h // 2, 235)


def test_text_like_strokes_remain_caption_candidates():
    assert p.observe_frame(*_frame(_glyphs))["caption_candidates"]


def test_drawn_shapes_and_long_edges_are_not_caption_candidates():
    def shape(put, width, height):        # shaded drawn body: bright bands between dark hatching
        for y in range(215, 245):
            for x in range(150, 330):
                put(x, y, 230 if y % 2 else 15)
    def diagram(put, width, height):      # a double rule, as in a boxed diagram
        for y in range(218, 228):
            for x in range(120, 360):
                put(x, y, 240 if y in (220, 223) else 10)
    def edge(put, width, height):         # a long highlighted edge, e.g. a scroll's rim
        for y in range(226, 236):
            for x in range(60, 420):
                put(x, y, 235 if y in (229, 232) else 10)
    for draw in (shape, diagram, edge):
        assert p.observe_frame(*_frame(draw))["caption_candidates"] == [], draw.__name__
    # Text next to a long edge is still found.
    def both(put, width, height):
        edge(put, width, height)
        _glyphs(put, width, height, y0=245)
    assert p.observe_frame(*_frame(both))["caption_candidates"]


def test_a_band_held_on_screen_as_the_cue_appears_reserves_it():
    # An end card seen in the onset frame and in the window's earliest frame,
    # though the cue's midpoint frame has already faded to black.
    held = with_targeted(sampled([]), [(11.0, [])], held=[CREDIT])
    assert max(hi for lo, hi in p._regions(CFG, held, 10, 12)[0] if hi - lo >= 52) < 907
    # Seen at onset only (not held) and nowhere else: unconfirmed.
    once = with_targeted(sampled([]), [(11.0, [])], onset=[CREDIT])
    assert p._regions(CFG, once, 10, 12)[0][0] == (13, 907)
    # An unheld onset band does not pair with a neighbouring sample.
    pair = with_targeted(sampled([]), [(11.0, []), (16.0, [CREDIT])], onset=[CREDIT])
    assert p._regions(CFG, pair, 10, 12)[0][0] == (13, 907)
    # A held band far from the cue does not reserve for it.
    assert p._regions(CFG, held, 600, 602)[0][0] == (13, 907)


def _dim_glyphs(put, width, height, background):
    for y in range(height):
        for x in range(width):
            put(x, y, background)
    for i in range(12):
        x = 180 + i * 10
        for y in range(225, 239):
            put(x - 1, y, 8); put(x + 2, y, 8)
            put(x, y, 140); put(x + 1, y, 140)
        for dx in range(-1, 5):
            put(x + dx, 232, 140)


def test_dim_text_is_found_only_on_a_dark_frame():
    dark = p.observe_frame(*_frame(lambda put, w, h: _dim_glyphs(put, w, h, 10)))
    assert dark["caption_candidates"]
    # The same grey strokes over a mid-tone picture are texture, not a card.
    mid = p.observe_frame(*_frame(lambda put, w, h: _dim_glyphs(put, w, h, 70)))
    assert mid["caption_candidates"] == []


def test_observed_shot_changes_become_the_known_scene_boundaries(tmp_path):
    from nvidia_transcribe.media import _bounded_file_fingerprint
    video = tmp_path / "cut.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=0x202020:s=160x90:r=25:d=2",
                    "-f", "lavfi", "-i", "color=c=white:s=160x90:r=25:d=2",
                    "-filter_complex", "[0][1]concat=n=2:v=1", "-pix_fmt", "yuv420p", str(video)],
                   check=True, timeout=60)
    source = {"fingerprint_sha256": _bounded_file_fingerprint(video), "duration_s": 4.0}
    # One occurrence whose onset window (onset - 0.35 s) spans the cut at 2.0 s.
    doc = p.observe_media(video, source, intervals=[(2.1, 3.5)])
    assert doc["status"] == "sampled" and len(doc["targeted_samples"]) == 1
    cuts = doc["targeted_samples"][0]["cuts_s"]
    assert len(cuts) == 1 and abs(cuts[0] - 2.0) <= .05
    assert doc["known_scene_boundaries_s"] == cuts
    assert p.admit_observations(doc, source) is doc


def test_earlier_observation_schema_is_named_not_reported_as_a_source_mismatch():
    old = {**observations(), "schema": "nemovox-presentation-observations/v1"}
    with pytest.raises(ValueError, match="earlier schema"):
        p.admit_observations(old, SOURCE)
