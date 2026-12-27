"""Within-episode term consistency (#137 G6)."""
import json

import pytest

from nvidia_transcribe import term_consistency as tc
from nvidia_transcribe.reasoning_uses import BUILT_IN
from nvidia_transcribe.recording_context import digest

CONTROLS = BUILT_IN.controls(tc.USE)


def row(i, source, english, status="corrected", **extra):
    return {"id": f"u{i:03d}", "source_text": source, "translated_text": english,
            "machine_translated_text": english, "translation_review_status": status, **extra}


def track(extra=()):
    """An episode-scale track: filler lines plus the term lines under test."""
    rows = [row(i, f"第{i}句话", f"Line {i}.") for i in range(30)]
    rows += [row(100 + i, s, e, **k) for i, (s, e, k) in enumerate(extra)]
    return rows


TERMS = [("城主来了", "The City Lord is here.", {}),
         ("城主是叛徒", "The castle lord is a traitor.", {}),
         ("石桥城城主", "a fake Stonebridge City lord", {}),
         ("城主大人", "insult the Lord like this?", {}),
         ("城主在哪", "Where is the lord of the city?", {"translation_review_budget_limited": {"x": 1}})]


def window(rows):
    return tc.plan(rows, {r["id"] for r in rows})["windows"][0]


def reply(groups):
    return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"groups": groups})}}]}


def group(revisions, term="城主", preferred="City Lord"):
    return {"source_term": term, "sense": "title", "preferred": preferred,
            "revisions": [{"id": i, "english": e} for i, e in revisions]}


def test_admission_converges_on_an_existing_rendering_only():
    w = window(track(TERMS))
    edits, records = tc.admit(w, [group([
        ("u101", "The City Lord is a traitor."),             # local replacement
        ("u103", "insult the City Lord like this?"),      # completes a partial rendering
        ("u102", "a fake Stonebridge City City Lord"),    # repeats the adjacent word
        ("u104", "Where is the City Lord?"),               # contingent row
        ("u001", "Line 1 City Lord."),                     # term not in the source
    ])])
    assert {e["id"]: e["to"] for e in edits} == {"u101": "The City Lord is a traitor.",
                                                  "u103": "insult the City Lord like this?"}
    assert {r["id"]: r["reason"] for r in records[0]["rejected"]} == {
        "u102": "duplicates_adjacent_word", "u104": "not_editable", "u001": "term_not_in_source"}
    # Unrevised lines that already read the rendering, in any capitalization.
    assert records[0]["anchors"] == ["u100", "u102"]


@pytest.mark.parametrize("revised,reason", [
    ("The City Lord is no traitor.", "span_is_not_the_preferred_rendering"),   # a second change
    ("The City Lord, a traitor.", "span_is_not_the_preferred_rendering"),      # punctuation change
    ("The City Lord is a traitor from the far northern mountains of the old kingdom.", "not_a_single_local_span"),
    ("The castle lord is a traitor.", "unchanged"),
])
def test_revision_must_be_one_local_rendering_span(revised, reason):
    edits, records = tc.admit(window(track(TERMS)), [group([("u101", revised)])])
    assert edits == [] and records[0]["rejected"] == [{"id": "u101", "reason": reason}]


def test_a_rendering_the_track_never_uses_is_not_admitted():
    edits, records = tc.admit(window(track(TERMS)), [group([("u101", "The Lord Castellan is a traitor.")],
                                                             preferred="Lord Castellan")])
    assert edits == [] and records[0]["rejected"][0]["reason"] == "preferred_rendering_not_in_track"


def test_possessives_and_capitalization_count_as_the_rendering():
    rows = track([("书院弟子", "a student of the Academy", {}), ("书院藏书", "the academy's library", {})])
    edits, _ = tc.admit(window(rows), [group([("u101", "the Academy's library")], term="书院",
                                             preferred="Academy")])
    assert [e["to"] for e in edits] == ["the Academy's library"]


def test_fractions_follow_the_episode_style_only_where_the_source_states_them():
    rows = track([("1/3", "One-third,", {}), ("1/5", "1/5", {}), ("比分1/5", "the score was 1/5", {}),
                  ("第五", "a 1/5 chance", {})])
    edits = tc.fraction_edits(window(rows)["lines"], set())
    assert [(e["id"], e["to"]) for e in edits] == [("u101", "one-fifth"), ("u102", "the score was one-fifth")]
    assert tc.fraction_edits(window(track([("1/5", "1/5", {})]))["lines"], set()) == []


def test_small_or_termless_tracks_are_not_admitted():
    assert tc.plan([row(i, "好", "Fine.") for i in range(40)], {f"u{i:03d}" for i in range(40)}) is None
    small = track(TERMS)[-8:]
    assert tc.plan(small, {r["id"] for r in small}) is None


class Progress:
    term_consistency = None

    def save(self):
        pass


class Client:
    def __init__(self, response):
        self.response, self.calls = response, 0

    def complete(self, **kwargs):
        self.calls += 1
        assert kwargs["response_format"]["schema"]["properties"]["groups"]["maxItems"] == tc.MAX_GROUPS
        return self.response


def test_acquire_applies_records_and_peels_back_exactly():
    rows = track(TERMS)
    original = json.loads(json.dumps(rows))
    progress, client = Progress(), Client(reply([group([("u101", "The City Lord is a traitor.")])]))
    report, changed, _, physical = tc.acquire(client, progress, rows, {r["id"] for r in rows}, {"run": 1})
    assert client.calls == physical == 1 and changed == 1
    assert report["term_edits"] == 1 and report["requests"] == 1 and report["status"] == "completed"
    edited = next(r for r in rows if r["id"] == "u101")
    assert edited["translated_text"] == "The City Lord is a traitor."
    assert edited["translation_term_consistency"]["from"] == "The castle lord is a traitor."
    checkpoint = {"term_consistency": {"record": progress.term_consistency, "sha256": digest(progress.term_consistency)}}
    assert tc.peel(checkpoint, rows, report) == original
    # Resume reuses the retained response: no second request.
    again = json.loads(json.dumps(original))
    assert tc.acquire(client, progress, again, {r["id"] for r in again}, {"run": 1})[1] == 1 and client.calls == 1
    # A tampered final text or an unreceipted edit is rejected.
    tampered = json.loads(json.dumps(rows))
    next(r for r in tampered if r["id"] == "u101")["translated_text"] = "The Lord is a traitor."
    with pytest.raises(ValueError):
        tc.peel(checkpoint, tampered, report)
    with pytest.raises(ValueError):
        tc.peel({}, rows, {"status": "not_admitted"})


def test_term_consistency_replay_preserves_the_owned_caption_conflict():
    rows = track(TERMS)
    target = next(r for r in rows if r["id"] == "u101")
    target["source_track_literal"] = {
        "event_id": "u101", "track_text": "长老是叛徒", "cue_ids": ["c101"],
        "authority": "editorial_source_track_not_speech", "alignment_sha256": "a" * 64,
        "canonical_source_sha256": digest(target["source_text"]),
    }
    progress = Progress()
    client = Client(reply([group([("u101", "The City Lord is a traitor.")])]))
    report, changed, _, _ = tc.acquire(client, progress, rows, {r["id"] for r in rows}, {})
    assert changed == 0
    record = progress.term_consistency
    assert tc.peel({"term_consistency": {"record": record, "sha256": digest(record)}}, rows, report) == rows


def test_unknown_attempt_is_not_replayed_and_unusable_response_changes_nothing():
    rows = track(TERMS)
    progress = Progress()
    progress.term_consistency = None
    report, changed, _, _ = tc.acquire(Client({"choices": [{"finish_reason": "length", "message": {"content": "{"}}]}),
                                       progress, rows, {r["id"] for r in rows}, {})
    assert changed == 0 and report["windows"][0]["status"] == "unavailable"
    progress.term_consistency["stages"][0]["status"] = "pending"
    progress.term_consistency["status"] = "building"
    with pytest.raises(ValueError, match="Unresolved term consistency request"):
        tc.acquire(Client(reply([])), progress, track(TERMS), {r["id"] for r in rows}, {})


def test_review_stage_applies_the_pass_and_replay_peels_it(tmp_path):
    from test_recording_review import Model, row as review_row, run
    from nvidia_transcribe.review_projection import replay_comparisons
    rows = [review_row(i, f"第{i}句话。", f"Line {i}.") for i in range(26)]
    rows += [review_row(26, "城主来了。", "The City Lord is here."),
             review_row(27, "城主是叛徒。", "The castle lord is a traitor.")]

    class Consistency(Model):
        def complete(self, *, messages, **kwargs):
            payload = json.loads(messages[-1]["content"])
            if "lines" in payload:
                self.calls.append(payload)
                return reply([group([("event-00027", "The City Lord is a traitor.")])])
            return super().complete(messages=messages, **kwargs)

    model = Consistency(lambda t, p: {"corrected_text": t["machine_translation"] if "machine_translation" in t
                                      else next(r["translated_text"] for r in rows if r["id"] == t["utterance_id"])})
    checkpoint = tmp_path / "review.json"
    out, report = run(rows, model, checkpoint_path=checkpoint)
    assert report["term_consistency"]["term_edits"] == 1 and sum("lines" in p for p in model.calls) == 1
    assert out[27]["translated_text"] == "The City Lord is a traitor."
    contract = {"utterances": out, "source_language": "zh", "translation_review": report}
    replay_comparisons(contract, json.loads(checkpoint.read_text()))
    out[27]["translated_text"] = "The Lord is a traitor."
    with pytest.raises(ValueError):
        replay_comparisons(contract, json.loads(checkpoint.read_text()))


def test_rendering_match_ignores_capitalization_of_the_preferred_form():
    rows = track([("剑意凌厉", "Sword intent cuts deep.", {}), ("全凭剑意", "All of it rides on the intent of the sword.", {})])
    edits, records = tc.admit(window(rows), [group([("u101", "All of it rides on sword intent.")], term="剑意",
                                                   preferred="Sword intent")])
    assert [e["to"] for e in edits] == ["All of it rides on sword intent."] and records[0]["anchors"] == ["u100"]


def test_a_resume_that_changes_the_track_gets_a_new_pass_but_never_replays_unknown_attempts():
    rows = track(TERMS)
    selected = {r["id"] for r in rows}
    progress, client = Progress(), Client(reply([group([("u101", "The City Lord is a traitor.")])]))
    tc.acquire(client, progress, rows, selected, {"run": 1})
    first = progress.term_consistency
    # A deferred comparison was decided on resume: another line now reads differently.
    resumed = track(TERMS)
    resumed[5]["translated_text"] = "Line five, decided."
    report, changed, _, _ = tc.acquire(client, progress, resumed, selected, {"run": 1})
    assert client.calls == 2 and changed == 1 and progress.term_consistency is not first
    # The track falls below admission: the received pass is dropped, nothing is requested.
    small = track(TERMS)[-8:]
    assert tc.acquire(client, progress, small, {r["id"] for r in small}, {"run": 1})[0]["status"] == "not_admitted"
    assert progress.term_consistency is None and client.calls == 2
    # An unknown attempt still blocks, even when the track changed.
    tc.acquire(client, progress, track(TERMS), selected, {"run": 1})
    progress.term_consistency["stages"][0]["status"] = "pending"
    with pytest.raises(ValueError, match="Stale term consistency checkpoint"):
        tc.acquire(client, progress, resumed, selected, {"run": 1})
    assert client.calls == 3


def test_a_deferred_comparison_does_not_block_the_pass(tmp_path):
    from test_recording_review import Model, row as review_row, run
    rows = [review_row(i, f"第{i}句话。", f"Line {i}.") for i in range(26)]
    rows += [review_row(26, "城主来了。", "The City Lord is here."),
             review_row(27, "城主是叛徒。", "The castle lord is a traitor.")]

    class Consistency(Model):
        def complete(self, *, messages, **kwargs):
            payload = json.loads(messages[-1]["content"])
            if "lines" in payload:
                return reply([group([("event-00027", "The City Lord is a traitor."),
                                     ("event-00003", "The City Lord 3.")])])
            return super().complete(messages=messages, **kwargs)

    def propose(t, p):
        current = next(r["translated_text"] for r in rows if r["id"] == t["utterance_id"])
        return {"corrected_text": "Line three, revised." if t["utterance_id"] == "event-00003" else current}

    model = Consistency(propose, compare=lambda p, k: reply({"decisions": {}}))
    out, report = run(rows, model, checkpoint_path=tmp_path / "review.json")
    assert report["status"] == "completed_with_deferred_comparisons" and report["deferred_comparison_ids"] == ["event-00003"]
    assert report["term_consistency"]["term_edits"] == 1
    assert out[27]["translated_text"] == "The City Lord is a traitor." and out[3]["translated_text"] == "Line 3."


def test_a_member_of_an_atomic_joint_allocation_is_edited_against_its_reviewed_text(tmp_path):
    from copy import deepcopy
    from test_recording_review import Model, row as review_row, run
    from nvidia_transcribe import connected_units
    rows = [review_row(i, f"第{i}句话。", f"Line {i}.") for i in range(26)]
    rows += [review_row(26, "城主来了。", "The City Lord is here.", start=300, end=301),
             review_row(27, "拿", "Take", start=400, end=401),
             review_row(28, "城主那个", "that castle lord thing.", start=401.1, end=402),
             review_row(29, "城主是叛徒。", "The castle lord is a traitor.", start=500, end=501)]
    for members in connected_units.nominate(rows):
        record = {**connected_units.request_record(members, []), "joint_mt": "Take that.", "joint_input_tokens": 8}
        for member in members:
            member["translation_unit_candidate"] = deepcopy(record)
    assert [27, 28] in connected_units.groups(rows)

    class Consistency(Model):
        def complete(self, *, messages, **kwargs):
            payload = json.loads(messages[-1]["content"])
            if "lines" in payload:
                return reply([group([("event-00028", "that City Lord thing."),
                                     ("event-00029", "The City Lord is a traitor.")])])
            return super().complete(messages=messages, **kwargs)

    joint = {"event-00027": "Grab", "event-00028": "that castle lord thing."}
    model = Consistency(lambda t, p: {"corrected_text": joint.get(t["utterance_id"]) or
                                      next(r["translated_text"] for r in rows if r["id"] == t["utterance_id"])})
    checkpoint = tmp_path / "review.json"
    out, report = run(rows, model, checkpoint_path=checkpoint)
    assert out[27]["translation_unit"]["selection"] == "jointly_adjudicated"
    assert report["term_consistency"]["term_edits"] == 2
    assert out[28]["translated_text"] == "that City Lord thing."
    assert out[27]["translation_review_passage"]["proposal_allocation"][1]["english"] == "that castle lord thing."
    connected_units.validate_selected_units(out)
    from nvidia_transcribe.review_projection import replay_comparisons
    replay_comparisons({"utterances": out, "source_language": "zh", "translation_review": report},
                       json.loads(checkpoint.read_text()))
    for damage in ({"to": "that castle lord thing."}, {"policy": "other"}, {"from": "that lord thing."}):
        forged = deepcopy(out)
        forged[28]["translation_term_consistency"].update(damage)
        with pytest.raises(ValueError):
            connected_units.validate_selected_units(forged)


def test_listed_alternatives_and_an_explanatory_aside_are_normalized():
    rows = track([("打开灵窍", "Open the spirit gates.", {}), ("灵窍闭塞", "The spirit gates are sealed.", {}),
                  ("一窍不通", "Not one of my vents is open.", {}), ("灵窍全开", "All the vents opened.", {})])
    groups = [{"source_term": "窍 / 灵窍", "sense": "body gates", "revisions": [
        {"id": "u102", "english": "Not one of my spirit gates is open."},
        {"id": "u103", "english": "All the spirit gates opened."}],
        "preferred": "spirit gates (already used in u100 and u101)"}]
    edits, records = tc.admit(window(rows), groups)
    assert [(e["id"], e["source_term"]) for e in edits] == [("u102", "窍"), ("u103", "灵窍")]
    assert records[0]["preferred"] == "spirit gates" and records[0]["anchors"] == ["u100", "u101"]
    summary = tc.summary({"stages": []}, edits, [{"status": "received", "groups": records}])
    assert [h["source_term"] for h in summary["harmonized"]] == ["窍", "灵窍"]


def test_a_romanization_matching_the_source_is_not_harmonized_away():
    rows = track([("白岩来了", "Baiyan is here.", {}), ("白岩走了", "Baiyan left.", {}),
                  ("白云回来了", "Baiyan is back.", {}), ("白云去追了", "Baiyun went after him.", {})])
    groups = [{"source_term": "白云", "sense": "a name", "preferred": "Baiyan", "revisions": [
        {"id": "u103", "english": "Baiyan went after him."}]}]
    edits, records = tc.admit(window(rows), groups)
    assert edits == [] and records[0]["rejected"] == [{"id": "u103", "reason": "romanization_contradicts_source"}]
    fix = [{"source_term": "白云", "sense": "a name", "preferred": "Baiyun", "revisions": [
        {"id": "u102", "english": "Baiyun is back."}]}]
    assert [e["to"] for e in tc.admit(window(rows), fix)[0]] == ["Baiyun is back."]


def titled(term, spelled, translated, anchors=2):
    """One line spells the whole term, ``anchors`` lines translate its title."""
    return window(track([(f"{term}来了", f"{spelled} is here.", {})]
                        + [(f"{term}第{i}次", f"{translated} again.", {}) for i in range(anchors)]))


def retitle(term, translated, preferred=None):
    return [group([("u100", f"{translated} is here.")], term=term, preferred=preferred or translated)]


@pytest.mark.parametrize("term,spelled,translated", [
    ("乐四爷", "Le Siye", "Master Le Si"),
    ("乐四爷", "Le Siye", "Master Lesi"),
    ("周将军", "Zhou Jiangjun", "General Zhou"),
    ("老莫", "Lao Mo", "Old Mo"),
])
def test_a_title_may_be_translated_while_its_name_stays_spelled(term, spelled, translated):
    edits, records = tc.admit(titled(term, spelled, translated), retitle(term, translated))
    assert [e["to"] for e in edits] == [f"{translated} is here."]
    assert records[0]["rejected"] == []


@pytest.mark.parametrize("term,spelled,translated", [
    ("乐四爷", "Le Siye", "Fourth Master Happy"),      # the name itself is translated
    ("乐四爷", "Le Siye", "Master Luo Si"),            # the name is spelled differently
    ("乐四爷", "Le Siye", "Master Le"),                # part of the name is lost
    ("何大人", "He Daren", "Lord he knows"),          # a pronoun, not the name
    ("大墟", "Daxu", "Great Ruins"),                  # no title in the term
    ("秦汉珍", "Qin Hanzhen", "Qin Treasure"),         # a given name is not a title
    ("先生", "Xiansheng", "Great Teacher"),            # a title without a name
])
def test_a_spelled_name_is_still_protected(term, spelled, translated):
    edits, records = tc.admit(titled(term, spelled, translated), retitle(term, translated))
    assert edits == [] and records[0]["rejected"] == [{"id": "u100", "reason": "romanization_contradicts_source"}]


def test_a_translated_title_needs_two_lines_that_already_use_it():
    edits, records = tc.admit(titled("老莫", "Lao Mo", "Old Mo", anchors=1), retitle("老莫", "Old Mo"))
    assert edits == [] and records[0]["rejected"] == [{"id": "u100", "reason": "too_few_title_anchors"}]


def test_a_finished_pass_keeps_the_rejections_it_recorded(monkeypatch):
    rows = track([("老莫来了", "Lao Mo is here.", {}), ("老莫走了", "Old Mo left.", {}), ("老莫呢", "Where is Old Mo?", {})])
    ids, answer = {r["id"] for r in rows}, reply(retitle("老莫", "Old Mo"))
    old, progress = json.loads(json.dumps(rows)), Progress()
    with monkeypatch.context() as m:                       # finished under the earlier guard
        m.setattr(tc, "_titled", lambda *a: False)
        m.setattr(tc, "name_families", lambda lines: [])
        report, count, _, _ = tc.acquire(Client(answer), progress, old, ids, {})
    assert count == 0 and old == rows
    record = progress.term_consistency
    assert tc.peel({"term_consistency": {"record": record, "sha256": digest(record)}}, old, report) == rows
    with monkeypatch.context() as m:                       # and resumed under this one
        m.setattr(tc, "name_families", lambda lines: [])
        assert tc.acquire(Client(answer), progress, old, ids, {})[:2] == (report, 0)
        # A new pass takes the edit.
        assert tc.acquire(Client(answer), Progress(), old, ids, {})[1] == 1
    assert old[30]["translated_text"] == "Old Mo is here."


def test_a_harmonization_cannot_drop_a_negation_or_neighbouring_words():
    rows = track([("宗主来了", "The Sect Leader is here.", {}), ("他不是宗主", "He is not the Sect Master.", {}),
                  ("他是宗主的凶手", "He is the Sect Master's killer.", {}),
                  ("宗主从未来过", "The Sect Master never came.", {}),
                  ("宗主走了", "The Sect Master left.", {})])
    edits, records = tc.admit(window(rows), [group([("u101", "He is the Sect Leader."),
                                                    ("u102", "He is the Sect Leader."),
                                                    ("u103", "The Sect Leader came."),
                                                    ("u104", "The Sect Leader left.")],
                                                   term="宗主", preferred="Sect Leader")])
    assert [e["id"] for e in edits] == ["u104"]
    assert {r["id"]: r["reason"] for r in records[0]["rejected"]} == {
        "u101": "removes_more_than_the_rendering", "u102": "removes_more_than_the_rendering",
        "u103": "removes_more_than_the_rendering"}


def test_replay_accepts_a_later_physical_withdrawal_of_a_row_the_pass_could_not_edit():
    from nvidia_transcribe.physical_authority import WITHDRAWN
    from nvidia_transcribe.recording_context import digest
    rows = track(TERMS)
    physical = rows[5]
    physical.update(translation_review_status="corrected", translated_text="A measured repair.",
                    machine_translated_text="Machine line.",
                    translation_comparative_review={"selection_authority": "measured_physical"})
    selected = {r["id"] for r in rows}
    progress = Progress()
    report, count, _, _ = tc.acquire(Client(reply([group([("u101", "The City Lord is a traitor.")])])),
                                     progress, rows, selected, {"run": 1})
    assert count == 1
    checkpoint = {"term_consistency": {"record": progress.term_consistency,
                                       "sha256": digest(progress.term_consistency)}}
    # Physical reconciliation afterwards withdraws the measured-physical row.
    physical.update(translated_text="Machine line.", translation_review_status=WITHDRAWN)
    peeled = tc.peel(checkpoint, rows, report)
    assert next(r for r in peeled if r["id"] == "u101")["translated_text"] == "The castle lord is a traitor."
    assert next(r for r in peeled if r is not None and r["id"] == physical["id"])["translated_text"] == "Machine line."
    # Any other change to a line the pass saw still breaks the binding.
    rows[6]["translated_text"] = "Changed later."
    with pytest.raises(ValueError, match="Term consistency report mismatch"):
        tc.peel(checkpoint, rows, report)


# --- related terms sharing a proper name (#145 K4) ---------------------------------

FAMILY = [("你来自无忧乡？", "Do you come from Wuyou Village?", {}),
          ("无忧乡在哪", "Where is Wuyou Village?", {}),
          ("无忧剑受到召唤", "The Worry-Free Sword answers a call.", {}),
          ("我是镇星君一脉", "I'm of the Zhenxing Jun lineage.", {}),
          ("星君，父子连心", "Star Lord—father and son, hearts as one.", {}),
          ("无忧无虑的日子", "Those carefree days.", {})]


def family_window(extra=FAMILY):
    rows = track(extra)
    return tc.plan(rows, {r["id"] for r in rows})["windows"][-1]


def family(revisions, name="无忧", members=("无忧乡", "无忧剑"), preferred="Wuyou"):
    return {**group(revisions, term=name, preferred=preferred), "members": list(members)}


def test_a_name_spelled_in_one_line_and_translated_in_another_is_put_to_the_model():
    w = family_window()
    assert w["name_families"] == [
        {"name": "无忧", "spelled": ["u100", "u101"], "translated": ["u102", "u105"], "other": []},
        {"name": "星君", "spelled": ["u103"], "translated": ["u104"], "other": []}]
    # The lines themselves and the dialogue just before them.
    assert [line["id"] for line in w["lines"]] == ["u028", "u029", "u100", "u101", "u102", "u103", "u104", "u105"]


def test_a_track_without_such_names_keeps_its_single_ordinary_request():
    rows = track(TERMS)
    [w] = tc.plan(rows, {r["id"] for r in rows})["windows"]
    assert "name_families" not in w and tc.request(w, CONTROLS)["messages"][0]["content"] == tc.PROMPT


def test_a_string_straddling_two_names_is_not_a_shared_name():
    rows = [("天魔众来了", "The Tianmo are here.", {}), ("都天魔王来了", "Demon King Dutian is here.", {})]
    ids = track(rows)
    assert len(tc.plan(ids, {r["id"] for r in ids})["windows"]) == 1


def test_ordinary_words_that_only_look_spelled_are_not_names():
    # "bu" + "shi" across word boundaries is not a spelling of 不是.
    rows = [("不是很好", "A tabu shield is good.", {}), ("不是吗", "Isn't it?", {})]
    ids = track(rows)
    assert len(tc.plan(ids, {r["id"] for r in ids})["windows"]) == 1


def test_a_spelling_breaks_into_words_only_between_syllables():
    # 是 has a rare reading "ti": "But I" is not 不是, "Lao Mo" is 老莫.
    assert tc._spells({"source": "我却从来都不是", "english": "But I've never been one."}, "不是") is False
    assert tc._spells({"source": "老莫是别人吗", "english": "Is Lao Mo's friend an outsider?"}, "老莫") is True
    assert tc._spells({"source": "老莫是别人吗", "english": "Is Laomo an outsider?"}, "老莫") is True


def test_a_family_converges_on_the_spelled_name():
    edits, records = tc.admit(family_window(), [
        family([("u102", "The Wuyou Sword answers a call.")]),
        family([("u104", "Zhenxing Jun—father and son, hearts as one.")], name="星君",
               members=("镇星君", "星君"), preferred="Zhenxing Jun")])
    assert {e["id"]: (e["rule"], e["to"]) for e in edits} == {
        "u102": ("family", "The Wuyou Sword answers a call."),
        "u104": ("family", "Zhenxing Jun—father and son, hearts as one.")}
    assert records[0]["members"] == ["无忧乡", "无忧剑"] and records[0]["anchors"] == ["u100", "u101"]


@pytest.mark.parametrize("change,status", [
    ({"members": ["无忧剑"]}, "not_a_shared_name"),                   # one term, not a family
    ({"members": ["无忧剑", "无忧剑"]}, "not_a_shared_name"),
    ({"members": ["无忧乡", "来自"]}, "not_a_shared_name"),           # does not hold the name
    ({"members": ["无忧乡", "无忧刀"]}, "not_a_shared_name"),         # not in the episode
    ({"source_term": "来自", "members": ["来自", "你来自"]}, "not_a_shared_name"),  # shared common words
])
def test_only_related_terms_holding_a_found_name_form_a_family(change, status):
    edits, [record] = tc.admit(family_window(), [{**family([("u102", "The Wuyou Sword answers a call.")]), **change}])
    assert edits == [] and record["status"] == status


@pytest.mark.parametrize("uid,text,preferred,reason", [
    ("u105", "Those Wuyou days.", "Wuyou", "no_family_member"),                     # an ordinary word
    ("u100", "Do you come from Worry-Free Village?", "Worry-Free", "not_a_translated_line"),
    ("u102", "The Carefree Sword answers a call.", "Carefree", "name_not_spelled"),  # a new rendering
    ("u102", "The Wuyou Sword is calling.", "Wuyou", "span_is_not_the_preferred_rendering"),
])
def test_a_family_edit_is_local_and_uses_the_spelled_name(uid, text, preferred, reason):
    edits, [record] = tc.admit(family_window(), [family([(uid, text)], preferred=preferred)])
    assert edits == [] and record["rejected"] == [{"id": uid, "reason": reason}]


class Replies(Client):
    def __init__(self, *responses):
        self.responses, self.calls, self.sent = responses, 0, []

    def complete(self, **kwargs):
        self.sent.append(kwargs)
        self.calls += 1
        return self.responses[self.calls - 1]


def test_families_are_a_second_request_reported_apart_and_peeled():
    rows = track(FAMILY)
    original = json.loads(json.dumps(rows))
    progress = Progress()
    client = Replies(reply([]), reply([family([("u102", "The Wuyou Sword answers a call.")])]))
    report, changed, _, physical = tc.acquire(client, progress, rows, {r["id"] for r in rows}, {})
    assert changed == 1 and physical == client.calls == 2
    # The ordinary request is what it would be without families.
    assert client.sent[0]["messages"][0]["content"] == tc.PROMPT and "name_families" not in client.sent[0]["messages"][1]["content"]
    assert report["families"] == [{"name": "无忧", "members": ["无忧乡", "无忧剑"], "preferred": "Wuyou", "sense": "title",
                                   "admitted": 1, "rejected": 0, "status": "admitted"}]
    # A family rendering belongs to this episode's lines, not to the series glossary.
    assert report["harmonized"] == [] and report["family_edits"] == 1 and report["term_edits"] == 0
    checkpoint = {"term_consistency": {"record": progress.term_consistency, "sha256": digest(progress.term_consistency)}}
    assert tc.peel(checkpoint, rows, report) == original


def test_a_line_the_ordinary_pass_edited_is_left_to_it():
    rows = track(FAMILY)
    first = reply([group([("u102", "The Wuyou Sword answers a call.")], term="无忧", preferred="Wuyou")])
    second = reply([family([("u102", "The Wuyou Sword answers a call.")])])
    report, changed, _, _ = tc.acquire(Replies(first, second), Progress(), rows, {r["id"] for r in rows}, {})
    assert changed == 1 and report["term_edits"] == 1 and report["family_edits"] == 0


def test_the_shared_rendering_is_the_part_that_spells_the_name():
    # The model may give one member's whole rendering as the preferred one.
    edits, [record] = tc.admit(family_window(), [family([("u102", "The Wuyou Sword answers a call.")], preferred="Wuyou Village")])
    assert [e["to"] for e in edits] == ["The Wuyou Sword answers a call."]
    assert record["preferred"] == edits[0]["preferred"] == "Wuyou"
    # The other member's own word does not come along.
    edits, _ = tc.admit(family_window(), [family([("u102", "The Wuyou Village answers a call.")], preferred="Wuyou Village")])
    assert edits == []


def test_a_finished_pass_is_checked_against_the_track_and_requests_it_recorded(monkeypatch):
    # A pass that asked no family question stays valid: its receipts bind what it asked.
    rows = track(FAMILY)
    original, progress = json.loads(json.dumps(rows)), Progress()
    with monkeypatch.context() as m:
        m.setattr(tc, "name_families", lambda lines: [])
        report, _, _, _ = tc.acquire(Client(reply([])), progress, rows, {r["id"] for r in rows}, {})
    def checkpoint(record):
        return {"term_consistency": {"record": record, "sha256": digest(record)}}
    assert tc.peel(checkpoint(progress.term_consistency), rows, report) == original
    # Another track, or a family question about lines the track does not have, is not.
    with pytest.raises(ValueError):
        tc.peel(checkpoint(progress.term_consistency), track(FAMILY[:-1]), report)
    client = Replies(reply([]), reply([]))
    progress = Progress()
    report, _, _, _ = tc.acquire(client, progress, rows, {r["id"] for r in rows}, {})
    record = json.loads(json.dumps(progress.term_consistency))
    record["plan"]["windows"][-1]["lines"][0]["english"] = "Another line."
    record["stages"][-1]["request"] = tc.request(record["plan"]["windows"][-1], CONTROLS)
    report = {**tc.summary(record, record["edits"], record["dispositions"]), "status": "completed"}
    with pytest.raises(ValueError):
        tc.peel(checkpoint(record), rows, report)


# --- #149 M2: evidence for a full title and its short form ---------------------

def scene(*rows, before=20, after=20):
    """Filler dialogue around the rows, as one episode."""
    lines = [(f"闲话{i}", f"Small talk {i}.", {}) for i in range(before)] + [(s, e, {}) for s, e in rows]
    lines += [(f"后话{i}", f"More talk {i}.", {}) for i in range(after)]
    return [row(i, s, e, **k) for i, (s, e, k) in enumerate(lines)]


TITLE = [("我是镇星君一脉", "I'm of the Zhenxing Jun lineage."), *[(f"路过{i}", f"Passing {i}.") for i in range(12)],
         ("你是镇星君本尊？", "Are you Lord Zhenxing himself?"), *[(f"沉默{i}", f"Silence {i}.") for i in range(12)],
         ("星君，父子连心", "Star Lord—father and son, hearts as one.")]


def evidence(rows):
    [w] = [w for w in tc.plan(rows, {r["id"] for r in rows})["windows"] if "name_families" in w]
    return w


def test_the_request_shows_every_line_with_the_string_and_the_dialogue_around_it():
    w = evidence(scene(*TITLE))
    [entry] = [f for f in w["name_families"] if f["name"] == "星君"]
    assert (entry["spelled"], entry["translated"], entry["other"]) == (["u020"], ["u046"], ["u033"])
    ids = [line["id"] for line in w["lines"]]
    assert ids == ["u019", "u020", "u021", "u032", "u033", "u034", *(f"u{i:03d}" for i in range(42, 51))]


def test_every_string_needs_one_explicit_answer():
    w = family_window()
    groups = tc.request(w, CONTROLS)["response_format"]["schema"]["properties"]["groups"]
    assert groups["minItems"] == groups["maxItems"] == len(w["name_families"])
    assert groups["items"]["properties"]["relation"]["enum"] == ["shared_name", "title_and_short_form", "unrelated"]
    assert "relation" in groups["items"]["required"]


def test_an_unrelated_answer_changes_nothing_even_with_a_revision():
    w, revision = family_window(), [("u102", "The Wuyou Sword answers a call.")]
    edits, [record] = tc.admit(w, [{**family(revision), "relation": "unrelated"}])
    assert edits == [] and record["status"] == "unrelated" and record["admitted"] == []
    edits, [record] = tc.admit(w, [{**family([], members=(), preferred=""), "relation": "unrelated"}])
    assert edits == [] and record["status"] == "unrelated"
    edits, _ = tc.admit(w, [{**family(revision), "relation": "shared_name"}])
    assert [e["id"] for e in edits] == ["u102"]


def test_a_nearby_line_is_evidence_only():
    w = evidence(scene(*TITLE))
    edits, [record] = tc.admit(w, [{**family([("u045", "Zhenxing Jun.")], name="星君", members=("镇星君", "星君"),
                                              preferred="Zhenxing Jun"), "relation": "title_and_short_form"}])
    assert edits == [] and record["rejected"][0]["reason"] == "term_not_in_source"


def test_a_review_finished_with_an_earlier_family_question_stays_valid():
    rows = track(FAMILY)
    original, ids, progress = json.loads(json.dumps(rows)), {r["id"] for r in rows}, Progress()
    answer = reply([family([("u102", "The Wuyou Sword answers a call.")])])
    report, count, _, _ = tc.acquire(Replies(reply([]), answer), progress, rows, ids, {})
    assert count == 1
    record = json.loads(json.dumps(progress.term_consistency))
    # Finished earlier: fewer lines shown, no "other" list, another wording and schema.
    window, stage = record["plan"]["windows"][-1], record["stages"][-1]
    held = {i for f in window["name_families"] for i in f["spelled"] + f["translated"]}
    for f in window["name_families"]:
        del f["other"]
    window["lines"] = [line for line in window["lines"] if line["id"] in held]
    stage["request"] = {**tc.request(window, CONTROLS), "response_format": {"type": "json_object"}}
    stage["request"]["messages"][0]["content"] = "An earlier question."
    record["edits"][0]["stage_sha256"] = digest(stage)
    rows[32]["translation_term_consistency"]["stage_sha256"] = digest(stage)
    report = {**tc.summary(record, record["edits"], record["dispositions"]), "status": "completed"}

    def checkpoint(r):
        return {"term_consistency": {"record": r, "sha256": digest(r)}}
    assert tc.peel(checkpoint(record), rows, report) == original
    # What was put to the model must still be this track.
    stage["request"]["messages"][1]["content"] = "{}"
    with pytest.raises(ValueError):
        tc.peel(checkpoint(record), rows, report)


# --- #149 M2: what an edit may change, judged by meaning rather than word count ---

def spelled_title(line, revised, term="国师", preferred="Guoshi", others=()):
    """One ordinary group: ``line`` is revised beside two lines that already use the rendering."""
    rows = track([(f"{term}来了", f"{preferred} is here.", {}), (f"{term}走了", f"{preferred} left.", {}), line, *others])
    edits, [record] = tc.admit(window(rows), [group([("u102", revised)], term=term, preferred=preferred)])
    return [e["to"] for e in edits], [r["reason"] for r in record["rejected"]]


@pytest.mark.parametrize("source,current,revised,term,preferred", [
    ("国师，朕等你很久了", "State Preceptor, we have waited.", "Guoshi, we have waited.", "国师", "Guoshi"),
    ("你是真星君本尊", "You're the True Star Lord himself?", "You're Zhenxing Jun himself?", "真星君", "Zhenxing Jun"),
    # The negation belongs to the term itself.
    ("哪里才是无忧乡", "Where is the Land of No Worry?", "Where is Wuyou Village?", "无忧乡", "Wuyou Village"),
    ("小七，忍忍", "Hang in there, Xiao Qi.", "Hang in there, Xiaoqi.", "小七", "Xiaoqi"),
    # A capitalized neighbour changes sides; "of" joins the name.
    ("去拿有穷之海", "Take the Sea of Finitude.", "Take the Youqiong Sea.", "有穷", "Youqiong"),
    ("末将为幽深旧部", "A follower from the depths.", "A follower of Youshen.", "幽深", "Youshen"),
    ("保护通天世界", "Protect the Heavenspan world.", "Protect the Tongtian World.", "通天", "Tongtian"),
])
def test_a_shorter_or_reordered_rendering_is_a_local_edit(source, current, revised, term, preferred):
    assert spelled_title((source, current, {}), revised, term, preferred) == ([revised], [])


@pytest.mark.parametrize("source,current,revised,reason", [
    ("他不是国师", "He is not the State Preceptor.", "He is Guoshi.", "removes_more_than_the_rendering"),
    ("他是国师的凶手", "He is the State Preceptor's killer.", "He is Guoshi.", "removes_more_than_the_rendering"),
    ("国师从未来过", "The Preceptor never came.", "Guoshi came.", "removes_more_than_the_rendering"),
    ("国师没来", "No Preceptor came.", "Guoshi came.", "removes_more_than_the_rendering"),
    ("国师杀了他", "The Preceptor killed him.", "Killed Guoshi him.", "span_is_not_the_preferred_rendering"),
    ("国师恨秦牧", "The Preceptor hates Qin Mu.", "Qin Mu hates Guoshi.", "span_is_not_the_preferred_rendering"),
    ("我们拿到了国师", "We caught the Preceptor.", "We Guoshi.", "removes_more_than_the_rendering"),
    ("国师的剑", "The sword of the Preceptor.", "The of Guoshi sword.", "span_is_not_the_preferred_rendering"),
    ("国师累了", "The State Preceptor is tired.", "Guoshi is exhausted.", "span_is_not_the_preferred_rendering"),
])
def test_a_shorter_rendering_still_cannot_change_the_rest_of_the_line(source, current, revised, reason):
    assert spelled_title((source, current, {}), revised) == ([], [reason])


def test_a_longer_source_term_only_pays_for_its_own_han_characters():
    # Four kana are one word; the old rendering may not take a neighbour with it.
    assert spelled_title(("ニンジャ来た", "Old shadow warrior came.", {}), "Ninja came.", "ニンジャ", "Ninja") == (
        [], ["removes_more_than_the_rendering"])


BARE = [("北辰魔君断江", "Beichen Mojun split the river.", {}), ("他还活着", "He is alive.", {}),
        ("有人见过魔君", "Someone saw the Demon Lord.", {}), ("拜见魔君", "We greet the Demon Lord!", {})]


def bare(relation, text, uid="u102"):
    w = evidence(track(BARE))
    return tc.admit(w, [{**family([(uid, text)], name="魔君", members=("北辰魔君", "魔君"), preferred="Beichen Mojun"),
                         "relation": relation}])


def test_a_short_title_inside_a_sentence_takes_the_short_spelling():
    for text in ("Someone saw Mojun.", "Someone saw Beichen Mojun."):  # the full title is asked for, the short form delivered
        edits, [record] = bare("title_and_short_form", text)
        assert [e["to"] for e in edits] == ["Someone saw Mojun."] and record["preferred"] == "Mojun"
    # A shared name inside other words may be an ordinary word.
    edits, [record] = bare("shared_name", "Someone saw Mojun.")
    assert edits == [] and record["rejected"] == [{"id": "u102", "reason": "no_family_member"}]


def test_a_finished_pass_never_gains_an_edit_a_later_rule_would_admit():
    rows = track(FAMILY[:3] + [("无忧刀在哪", "Where is the Blade of No Worry?", {})])
    w = evidence(rows)
    answer = [family([("u103", "Where is the Wuyou Blade?")], members=("无忧乡", "无忧刀"))]
    assert [e["id"] for e in tc.admit(w, answer)[0]] == ["u103"]
    edits, [record] = tc.admit(w, answer, kept={(0, "u103"): ["removes_more_than_the_rendering"]})
    assert edits == [] and record["rejected"] == [{"id": "u103", "reason": "removes_more_than_the_rendering"}]


def test_the_first_part_of_a_longer_name_is_not_its_short_title():
    rows = track([("读山海经", "Read the Shan Hai Jing.", {}), ("翻过山海", "Across mountains and seas.", {})])
    w = evidence(rows)
    edits, [record] = tc.admit(w, [{**family([("u101", "Across the Shan Hai.")], name="山海", members=("山海经", "山海"),
                                              preferred="Shan Hai Jing"), "relation": "title_and_short_form"}])
    assert edits == [] and record["rejected"] == [{"id": "u101", "reason": "no_family_member"}]


def test_a_line_refused_once_and_then_admitted_replays_as_recorded():
    rows = track([("无忧剑来了", "The Wuyou Sword is here.", {}), ("无忧剑", "The Worry-Free Sword.", {})])
    ids, original, progress = {r["id"] for r in rows}, json.loads(json.dumps(rows)), Progress()
    answer = reply([group([("u101", "The Worry-Free Sword."), ("u101", "The Wuyou Sword."), ("u101", "Wuyou Sword!")],
                          term="无忧剑", preferred="Wuyou Sword")])
    report, count, _, _ = tc.acquire(Replies(answer, reply([])), progress, rows, ids, {})
    record = progress.term_consistency
    assert count == 1 and [x["reason"] for x in record["dispositions"][0]["groups"][0]["rejected"]] == [
        "unchanged", "line_in_another_group"]
    assert tc.peel({"term_consistency": {"record": record, "sha256": digest(record)}}, rows, report) == original


# --- #149 M5: a term most lines translate --------------------------------------

RUINS = [("我在大墟长大", "I grew up in the Great Ruins.", {}), ("回到大墟", "Back to the Great Ruins.", {}),
         ("大墟很暗", "The Great Ruins are dark.", {}), ("我们身处大墟", "We're in Daxu.", {}),
         ("按照大墟的规矩来", "We follow Daxu's rules.", {})]


def term_window(rows):
    rows = rows if "id" in rows[0] else track(rows)
    return next((w for w in tc.plan(rows, {r["id"] for r in rows})["windows"] if "translated_terms" in w), None)


def translated(revisions, rows=RUINS, name="大墟", preferred="the Great Ruins", kind="place", settled=frozenset()):
    answer = {"source_term": name, "kind": kind, "sense": "", "preferred": preferred,
              "revisions": [{"id": i, "english": e} for i, e in revisions]}
    return tc.admit(term_window(rows), [answer], settled=settled)


def test_a_spelled_line_takes_the_translation_most_lines_use():
    edits, [record] = translated([("u103", "We're in the Great Ruins."), ("u104", "We follow the Great Ruins' rules.")])
    assert [(e["id"], e["to"], e["rule"]) for e in edits] == [
        ("u103", "We're in the Great Ruins.", "family"), ("u104", "We follow the Great Ruins' rules.", "family")]
    assert record["members"] == ["大墟"] and record["anchors"] == ["u100", "u101", "u102"]


@pytest.mark.parametrize("rows", [
    RUINS[1:], RUINS[2:], RUINS[2:4],                                   # tied, minority, a single line each
    [("大墟远吗", "Is the Old Waste far?", {}), *RUINS[1:4]],            # three translations, two of them alike
    [r if "Daxu" not in r[1] else (r[0], r[1].replace("Daxu", "the Great Ruins"), {}) for r in RUINS],  # nothing spelled
])
def test_only_a_translation_most_lines_share_is_put_to_the_model(rows):
    assert term_window(rows) is None


@pytest.mark.parametrize("uid,text,preferred,reason", [
    ("u103", "We're in the Old Ruins.", "the Old Ruins", "translation_not_used_by_most_lines"),
    ("u100", "I was raised in the Great Ruins.", "the Great Ruins", "not_a_spelled_line"),
    ("u103", "We're lost in the Great Ruins.", "the Great Ruins", "span_is_not_the_preferred_rendering"),
    ("u103", "We're in Daxu now.", "Daxu", "span_is_not_the_preferred_rendering"),
])
def test_a_translated_term_edit_is_local_and_from_spelling_to_translation(uid, text, preferred, reason):
    edits, [record] = translated([(uid, text)], preferred=preferred)
    assert edits == [] and record["rejected"] == [{"id": uid, "reason": reason}]


BELL = [("金铃来了", "Golden Bell is here.", {}), ("金铃走了", "Golden Bell left.", {}),
        ("金铃呢", "Where is Golden Bell?", {}), ("找金铃", "Find Jin Ling.", {})]


@pytest.mark.parametrize("kind", ["person", "group", "undecided", None])
def test_a_person_with_a_mistranslated_majority_keeps_the_spelling(kind):
    revision = [("u103", "Find Golden Bell.")]
    edits, [record] = translated(revision, BELL, "金铃", "Golden Bell", kind)
    assert edits == [] and record["status"] == "spelling_kept"
    # Nor does the ordinary request get past the guard.
    edits, [record] = tc.admit(window(track(BELL)), [group(revision, term="金铃", preferred="Golden Bell")])
    assert edits == [] and record["rejected"] == [{"id": "u103", "reason": "romanization_contradicts_source"}]


@pytest.mark.parametrize("kind", ["place", "object_or_technique", "rank_or_title"])
def test_a_place_thing_or_rank_takes_the_translation(kind):
    assert [e["id"] for e in translated([("u103", "We're in the Great Ruins.")], kind=kind)[0]] == ["u103"]


def test_a_string_already_brought_to_its_spelling_is_not_turned_around():
    for settled in ({"大墟"}, {"大墟城"}):
        edits, [record] = translated([("u103", "We're in the Great Ruins.")], settled=settled)
        assert edits == [] and record["status"] == "spelling_kept"


def test_the_term_question_is_asked_apart_and_its_edits_are_peeled():
    rows = track(RUINS)
    ids, original, progress = {r["id"] for r in rows}, json.loads(json.dumps(rows)), Progress()
    answer = reply([{"source_term": "大墟", "kind": "place", "sense": "a place", "preferred": "Great Ruins",
                     "revisions": [{"id": "u103", "english": "We're in the Great Ruins."}]}])
    client = Replies(reply([]), reply([]), answer)
    report, count, _, physical = tc.acquire(client, progress, rows, ids, {})
    assert (count, physical, report["family_edits"]) == (1, 3, 1)
    family_schema, term_schema = (s["response_format"]["schema"]["properties"]["groups"] for s in client.sent[1:])
    assert client.sent[1]["messages"][0]["content"] == tc.FAMILY_PROMPT and "relation" in family_schema["items"]["required"]
    assert client.sent[2]["messages"][0]["content"] == tc.TERM_PROMPT and term_schema["minItems"] == term_schema["maxItems"] == 1
    assert term_schema["items"]["properties"]["kind"]["enum"] == [
        "person", "group", "place", "object_or_technique", "rank_or_title", "undecided"]
    record = progress.term_consistency
    receipt = {"term_consistency": {"record": record, "sha256": digest(record)}}
    assert tc.peel(receipt, rows, report) == original


REALM = [("上苍来的", "He is from Highest Heaven.", {}), ("上苍很远", "Highest Heaven is far away.", {}),
         ("尝尝我上苍的茶", "Try some Azure Sky tea from my Shangcang.", {}),
         ("上苍不是上苍", "Shangcang is not the Upper Heaven.", {})]


def realm_group(uid, text):
    return [group([(uid, text)], term="上苍", preferred="Highest Heaven")]


def test_a_rendering_does_not_replace_other_words_of_a_line_that_spells_the_term():
    w = window(track(REALM))
    edits, [record] = tc.admit(w, realm_group("u102", "Try some Highest Heaven tea from my Shangcang."))
    assert edits == [] and record["rejected"] == [{"id": "u102", "reason": "term_already_rendered"}]
    # The source holds the term twice and one occurrence is not spelled.
    assert [e["id"] for e in tc.admit(w, realm_group("u103", "Shangcang is not the Highest Heaven."))[0]] == ["u103"]


def test_a_finished_pass_keeps_such_an_edit_it_delivered():
    rows = track(REALM)
    frozen = tc.plan(rows, {r["id"] for r in rows})
    frozen["windows"] = frozen["windows"][:1]
    response = reply(realm_group("u102", "Try some Highest Heaven tea from my Shangcang."))
    stage = {"request": tc.request(frozen["windows"][0], CONTROLS), "status": "received",
             "response": response, "response_sha256": digest(response)}
    assert tc.outcome(frozen, [stage])[0] == []
    recorded = [{"status": "received", "groups": [{"group": 0, "rejected": []}]}]
    assert [e["id"] for e in tc.outcome(frozen, [stage], recorded)[0]] == ["u102"]


# --- roadmap #143 review -------------------------------------------------------

def replayed(rows, *groups):
    ids, original, progress = {r["id"] for r in rows}, json.loads(json.dumps(rows)), Progress()
    report, *_ = tc.acquire(Replies(*[reply(list(groups))] + [reply([])] * 2), progress, rows, ids, {})
    record = progress.term_consistency
    assert tc.peel({"term_consistency": {"record": record, "sha256": digest(record)}}, rows, report) == original
    return record["dispositions"][0]["groups"]


def test_a_line_a_refused_title_had_claimed_stays_claimed_on_replay():
    rows = track([("老莫的城主", "Lao Mo's castle lord.", {}), ("老莫来了", "Old Mo is here.", {}),
                  ("城主走了", "The City Lord left.", {}), ("城主", "City Lord!", {})])
    first, second = replayed(rows, group([("u100", "Old Mo's castle lord.")], term="老莫", preferred="Old Mo"),
                             group([("u100", "Lao Mo's City Lord.")]))
    assert first["rejected"] == [{"id": "u100", "reason": "too_few_title_anchors"}]
    assert second["rejected"] == [{"id": "u100", "reason": "line_in_another_group"}]


def test_an_invalid_revision_before_a_valid_one_replays_as_recorded():
    rows = track([("城主来了", "The City Lord is here.", {}), ("城主走了", "The castle lord left.", {})])
    [record] = replayed(rows, group([("u101", " "), ("u101", "The City Lord left.")]))
    assert record["admitted"] == ["u101"] and [x["reason"] for x in record["rejected"]] == ["invalid_text"]


def test_a_request_that_was_never_sent_is_asked_after_the_fix():
    from nvidia_transcribe.ninfer_messages_client import RequestNotSent
    class Refused(Client):
        def complete(self, **kwargs):
            raise RequestNotSent("refused")
    progress, rows = Progress(), track(TERMS)
    selected = {r["id"] for r in rows}
    with pytest.raises(RequestNotSent):
        tc.acquire(Refused(None), progress, rows, selected, {"run": 1})
    client = Client(reply([]))
    tc.acquire(client, progress, rows, selected, {"run": "corrected settings"})
    assert client.calls == 1
