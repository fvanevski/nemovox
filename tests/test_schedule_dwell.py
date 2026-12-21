"""Exact minimax, physical delivery and opt-in consumer regressions for #80."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from itertools import product
import json

import pytest

from nvidia_transcribe.delivery_validation import render_inventory
from nvidia_transcribe.schedule_dwell import improve_schedule, lead_in_seconds, optimal_ticks
from nvidia_transcribe.subtitles import SubtitleConfig, SubtitleCue, render_subtitles


def fixture():
    return {"source_language": "en", "target_language": "en", "source": {"duration_s": 10},
            "utterances": [{"id": "a", "speaker_id": "SPK_A",
                            "source_text": "Counterintuitive. Go.",
                            "translated_text": "Counterintuitive. Go.",
                            "source_start": 1.0, "source_end": 2.7,
                            "timestamp_provenance": {"timing_status": "full"}}]}


def config():
    return SubtitleConfig(max_chars=18, max_lines=1, min_display_s=.5,
                          target_cps=8, ass_layout="standard",
                          schedule_aware_dwell=False, constituent_srt_lines=False)


def test_solver_exhaustive_small_states():
    for weights in product(range(1, 5), repeat=3):
        for caps in product(range(1, 4), repeat=3):
            choices = list(product(*(range(1, c + 1) for c in caps)))
            for total in range(3, sum(caps) + 1):
                out = optimal_ticks(weights, total, [1]*3, caps)
                peak = lambda ds: max(Fraction(w, d) for w, d in zip(weights, ds))
                assert sum(out) == total
                assert all(1 <= d <= c for d, c in zip(out, caps))
                assert peak(out) == min(peak(ds) for ds in choices if sum(ds) == total)
    assert optimal_ticks([1, 2], 3, [2, 2], [3, 3]) is None
    assert optimal_ticks([1], 4, [1], [3]) is None
    assert optimal_ticks([0], 1, [1], [1]) is None


def scheduled():
    return [SubtitleCue("a", b, e, t, "SPK_A", raw_start=b, raw_end=e,
                        source_intervals=[(1., 2.7)], display_order=i,
                        display_allocation_basis="coarse_event_text_partition")
            for i, (b, e, t) in enumerate([(1., 2.09, "Counterintuitive."), (2.09, 2.7, "Go.")])]


def test_witnessed_schedule_changes_only_display_times():
    source = scheduled()
    a, s = deepcopy(source), deepcopy(source)
    report = improve_schedule(fixture()["utterances"], source, a, s, [], config(),
                              region_key=lambda b,e: None)
    assert report["decisions"][0]["state"] == "applied"
    assert [(c.start,c.end) for c in a] == [(1.,2.2),(2.2,2.7)]
    assert a == s and source == scheduled()
    for before, after in zip(source, a):
        assert replace(after, start=before.start, end=before.end,
                       conflicts=before.conflicts) == before


@pytest.mark.parametrize("case", ["overlap", "scene", "region", "different", "lineage",
                                  "excluded", "joint", "measurement", "infeasible", "cap", "adequate"])
def test_unsafe_or_unhelpful_schedule_unchanged(case):
    rows = fixture()["utterances"]
    source = scheduled()
    a, s = deepcopy(source), deepcopy(source)
    cfg = config()
    kwargs = {"region_key": lambda b,e: None}
    excluded = []
    if case == "overlap":
        rows.append({"id":"b", "source_start":2., "source_end":2.5})
    elif case == "scene":
        kwargs["scene_boundaries"] = [2.1]
    elif case == "region":
        kwargs["region_key"] = lambda b,e: b < 2.15 < e
    elif case == "different":
        s[0].end = 2.1
    elif case == "lineage":
        rows[0]["source_lineage"] = {"policy":"source-recovery/v1"}
    elif case == "excluded":
        excluded = deepcopy(a[:1])
    elif case == "joint":
        a[0].unit_occurrence_ids = ["a", "b"]
    elif case == "measurement":
        kwargs["measurement_available"] = False
    elif case == "infeasible":
        cfg = replace(cfg, max_display_s=.6)
    elif case == "cap":
        cfg = replace(cfg, max_display_s=1.09)
    elif case == "adequate":
        cfg = replace(cfg, target_cps=40)
    saved = deepcopy((source,a,s,rows,excluded))
    report = improve_schedule(rows,source,a,s,excluded,cfg,**kwargs)
    assert not any(d["state"] == "applied" for d in report["decisions"])
    assert (source,a,s,rows,excluded) == saved


def render(contract, folder, cfg, formats=("srt","ass")):
    folder.mkdir()
    out = render_subtitles(contract, output_dir=folder, episode_stem="fixture",
                           formats=formats, config=cfg)
    data = {fmt:(folder/f"fixture.en.{fmt}").read_bytes() for fmt in formats}
    inv = render_inventory(contract, {"files": out["outputs"], "subtitles":out["stats"],
                                      "cue_lineage":out["cue_lineage"],
                                      "srt_cue_lineage":out["srt_cue_lineage"]}, data)
    assert all(inv["formats"][fmt]["state"] == "physical_events_reconciled" for fmt in formats)
    return out, data


def test_real_physical_delivery_and_disabled_equivalence(tmp_path):
    contract = fixture()
    saved = deepcopy(contract)
    ordinary, data = render(contract,tmp_path/"ordinary",config())
    disabled, copy = render(contract,tmp_path/"disabled",replace(config(),schedule_aware_dwell=False))
    changed, new = render(contract,tmp_path/"automatic",replace(config(),schedule_aware_dwell=None))
    explicit, explicit_bytes = render(contract,tmp_path/"enabled",replace(config(),schedule_aware_dwell=True))
    assert new == explicit_bytes
    assert changed["adaptive_admission"]["schedule_aware_dwell"]["mode"]=="auto"
    assert changed["adaptive_admission"]["schedule_aware_dwell"]["applied"]==1
    assert changed["schedule_aware_dwell"]==explicit["schedule_aware_dwell"]
    assert data == copy
    assert "schedule_aware_dwell" not in ordinary and "schedule_aware_dwell" not in disabled
    assert changed["schedule_aware_dwell"]["decisions"][0]["state"] == "applied"
    for fmt,key in (("srt","srt_cue_lineage"),("ass","cue_lineage")):
        assert new[fmt] != data[fmt]
        before, after = ordinary[key], changed[key]
        assert len(before) == len(after) == 2
        # Dwell keeps the owner's anchored onset; bounded lead-in may differ
        # because it depends on each fragment's final reading pressure.
        def anchor(row):
            return round(row["display_interval"][0] + float(lead_in_seconds(row["conflicts"])), 2)
        assert anchor(before[0]) == anchor(after[0])
        assert before[-1]["display_interval"][1] == after[-1]["display_interval"][1]
        assert after[0]["display_interval"][1] == after[1]["display_interval"][0]
        def peak(items):
            return max(len(r["text"])/(r["display_interval"][1]-r["display_interval"][0]) for r in items)
        # Dwell's guarded gain is measured on its own input schedule; lead-in
        # can relieve the ordinary arm too, so the final outputs only must not
        # get worse.
        decision = changed["schedule_aware_dwell"]["decisions"][0]
        assert decision["prior_peak_cps"] - decision["proposed_peak_cps"] >= 1
        assert peak(after) <= peak(before)
        for b,a in zip(before,after):
            assert {k:v for k,v in b.items() if k not in ("display_interval","conflicts")} == {
                k:v for k,v in a.items() if k not in ("display_interval","conflicts")}
    assert contract == saved


@pytest.mark.parametrize("fmt", ["srt","ass"])
def test_single_format_option_is_noop(tmp_path,fmt):
    a,old=render(fixture(),tmp_path/"base",config(),(fmt,))
    b,new=render(fixture(),tmp_path/"auto",replace(config(),schedule_aware_dwell=None),(fmt,))
    assert old == new and b["schedule_aware_dwell"]["state"] == "requires_both_formats"


def test_public_cli_rerender_preserves_input_and_skips_models(tmp_path, monkeypatch):
    from nvidia_transcribe import cli
    def forbidden(*args, **kwargs):
        pytest.fail("Offline renderer accessed model resolution")
    monkeypatch.setattr(cli,"load_model_resources",forbidden)
    monkeypatch.setattr(cli,"ModelLifecycle",forbidden)
    raw = json.dumps(fixture()).encode()
    (tmp_path/"translated.contract.json").write_bytes(raw)
    assert cli.main(["generate-subtitles","--re-render","--output-dir",str(tmp_path),
                     "--episode-stem","fixture","--ass-layout","standard","--max-chars","18",
                     "--max-lines","1","--min-display",".5","--target-cps","8"]) == 0
    meta=json.loads((tmp_path/"subtitles.metadata.json").read_text())
    assert meta["render_config"]["schedule_aware_dwell"] is None
    assert meta["adaptive_admission"]["schedule_aware_dwell"]["mode"]=="auto"
    assert meta["schedule_aware_dwell"]["decisions"][0]["state"] == "applied"
    assert (tmp_path/"translated.contract.json").read_bytes() == raw
    render_inventory(fixture(),meta,{f:(tmp_path/f"fixture.en.{f}").read_bytes() for f in ("srt","ass")})


def test_studio_render_options_and_actual_offline_job(tmp_path,monkeypatch):
    from nvidia_transcribe import cli
    from nvidia_transcribe.studio_api import (JobRequest, JobRunner, OfflineRenderOptions,
                                               Options, Source, StudioConfig)
    assert Options().schedule_aware_dwell is None
    assert "--schedule-aware-dwell" not in Options().render_args()
    opts = dict(max_chars=18, max_lines=1, min_display=.5, target_cps=8, ass_layout="standard")
    assert "--schedule-aware-dwell" in OfflineRenderOptions(**opts,schedule_aware_dwell=True).render_args()
    assert "--no-schedule-aware-dwell" in OfflineRenderOptions(**opts,schedule_aware_dwell=False).render_args()
    def forbidden(*args, **kwargs):
        pytest.fail("Offline Studio job accessed model resolution")
    monkeypatch.setattr(cli,"load_model_resources",forbidden)
    monkeypatch.setattr(cli,"ModelLifecycle",forbidden)
    runner=JobRunner(StudioConfig(job_root=tmp_path/"jobs",upload_root=tmp_path/"uploads",
                                  media_roots=(tmp_path,)))
    try:
        monkeypatch.setattr(runner.executor,"submit",lambda *a,**kw: None)
        spec=JobRequest(source=Source(kind="contract",value="synthetic"),
                        options=Options(translation_review="off",**opts))
        raw=json.dumps(fixture()).encode()
        child=runner.submit(spec,None,snapshot=(raw,None,"a"*32,None))
        def command(job_id,args,stage,progress):
            assert "--schedule-aware-dwell" not in args and "--no-schedule-aware-dwell" not in args
            assert "--re-render" in args
            assert cli.main(args) == 0
        monkeypatch.setattr(runner,"_command",command)
        runner._run(child["id"])
        assert runner.get(child["id"])["state"] == "complete"
        output=runner.config.job_root/child["id"]/"output"
        meta=json.loads((output/"subtitles.metadata.json").read_text())
        assert meta["schedule_aware_dwell"]["decisions"][0]["state"] == "applied"
        assert (output/"translated.contract.json").read_bytes() == raw
        render_inventory(fixture(),meta,{f:(output/f"subtitles.en.{f}").read_bytes() for f in ("srt","ass")})
    finally:
        runner.executor.shutdown()


def _window(onset, cuts=()):
    return {"onset_s": onset, "window_s": [round(onset - .35, 3), round(onset + .25, 3)],
            "frame_interval_s": .04, "cuts_s": list(cuts)}


def _cue(uid, start, end, text, order):
    return SubtitleCue(utterance_id=uid, start=start, end=end, text=text, speaker="SPK_A",
                       raw_start=start, raw_end=end, display_order=order)


def test_lead_in_moves_only_pressured_cue_into_free_time_and_only_as_needed():
    from nvidia_transcribe.schedule_dwell import apply_lead_in
    cfg = SubtitleConfig()                                    # warning 22 CPS
    prev = _cue("p", 0.0, 9.0, "Earlier line.", 0)
    hot = _cue("h", 10.0, 11.0, "x" * 24, 1)                  # 24 CPS, needs 1.10 s
    calm = _cue("c", 11.0, 13.0, "Fine.", 2)
    assert apply_lead_in([prev, hot, calm], SubtitleConfig(), windows=[_window(10.0), _window(11.0)]) == 1
    assert (hot.start, hot.end, hot.raw_start) == (9.9, 11.0, 10.0)
    assert hot.conflicts == ["display_lead_in:0.10s"]          # pressure resolved
    assert (calm.start, prev.end) == (11.0, 9.0) and calm.conflicts == []


def test_lead_in_is_bounded_and_keeps_residual_pressure_explicit():
    from nvidia_transcribe.schedule_dwell import apply_lead_in
    hot = _cue("h", 10.0, 10.5, "x" * 20, 0)                  # 40 CPS
    assert apply_lead_in([hot], SubtitleConfig(), windows=[_window(10.0)]) == 1
    assert hot.start == 9.7
    assert hot.conflicts == ["display_lead_in:0.30s", "high_reading_speed:25.0cps"]


@pytest.mark.parametrize("case", ["abutting", "concurrent", "scene", "region", "calm",
                                  "no_window", "cut_at_onset", "cut_just_after_onset"])
def test_lead_in_negative_boundaries(case):
    from nvidia_transcribe.schedule_dwell import apply_lead_in
    hot = _cue("h", 10.0, 10.5, "x" * 20, 1)
    others = {"abutting": [_cue("p", 8.0, 10.0, "Before.", 0)],
              "concurrent": [_cue("p", 9.5, 10.4, "Overlapping speech.", 0)]}.get(case, [])
    if case == "calm":
        hot.text = "Ok."
    kw = {"scene_boundaries": [10.0]} if case == "scene" else {}
    kw["windows"] = {"no_window": [_window(20.0)], "cut_at_onset": [_window(10.0, [10.0])],
                     "cut_just_after_onset": [_window(10.0, [10.04])]}.get(case, [_window(10.0)])
    if case == "region":
        kw["region_key"] = lambda start, end: start >= 10.0
    assert apply_lead_in([*others, hot], SubtitleConfig(), **kw) == 0
    assert hot.start == 10.0 and not any(v.startswith("display_lead_in:") for v in hot.conflicts)


def test_scene_boundary_inside_lead_window_limits_lead():
    from nvidia_transcribe.schedule_dwell import apply_lead_in
    hot = _cue("h", 10.0, 10.5, "x" * 20, 0)
    assert apply_lead_in([hot], SubtitleConfig(), windows=[_window(10.0)], scene_boundaries=[9.85]) == 1
    assert hot.start == 9.85 and hot.conflicts[0] == "display_lead_in:0.15s"


def test_observed_cut_in_lead_window_starts_cue_at_the_cut():
    from nvidia_transcribe.schedule_dwell import apply_lead_in
    hot = _cue("h", 10.0, 10.5, "x" * 20, 0)
    assert apply_lead_in([hot], SubtitleConfig(), windows=[_window(10.0, [9.6, 9.88])]) == 1
    assert hot.start == 9.88 and hot.conflicts[0] == "display_lead_in:0.12s"
    late = _cue("l", 10.3, 10.8, "x" * 20, 0)                 # window ends at 10.25
    assert apply_lead_in([late], SubtitleConfig(), windows=[_window(10.0)]) == 0


def test_physical_gain_compares_anchored_onsets_across_lead_in():
    from nvidia_transcribe.pressure_delivery import _onset, nonpressure_conflicts
    before = {"event": ["0:00:09.70", "0:00:10.50"], "conflicts": ["display_lead_in:0.30s"]}
    after = {"event": ["0:00:09.90", "0:00:10.50"], "conflicts": ["display_lead_in:0.10s"]}
    assert _onset(before) == _onset(after)
    assert not nonpressure_conflicts(after) - nonpressure_conflicts(before)
