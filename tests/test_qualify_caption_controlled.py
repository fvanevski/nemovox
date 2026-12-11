"""CPU tests for the controlled experimental protocol (no model calls)."""
import pytest
from scripts import build_caption_controls as b, qualify_caption_controlled as c


def test_frozen_scene_and_counterfactual_design():
    assert len(b.SCENES)==4
    assert {v[0] for v in b.SCENES.values()}=={"fr","zh"}
    assert len(c.HELD)==len(c.VARIANTS)==2
    assert c.LIMITS["max_arms"]==6
    assert c.LIMITS["fresh_full_asr"]==5
    for role,(lang,script) in b.SCENES.items():
        assert len(script)*b.SLOT==b.DURATION
        events=[{"slot":i,"speaker":0,"start_s":i*b.SLOT+1,
                 "end_s":i*b.SLOT+2,"source":x[0]} for i,x in enumerate(script)]
        positive=b.cues_for(role,lang,events,"correct")
        control=b.cues_for(role,lang,events,"control")
        assert any(v["style"]=="Label" for v in positive)
        assert all(0<=v["start"]<v["end"]<=b.DURATION for v in positive+control)
        assert len(positive)==8
        if lang=="fr":
            assert not control
        else:
            assert any(v["style"]=="Lyric" for v in control)
            assert next(v for v in control if v["slot"]==3)["literal"]==b.MISLEADING[lang]
        if role.startswith("held"):
            assert next(v for v in positive if v["slot"]==5)["literal"]==b.FRAGMENT[lang]


def test_terminal_meter_rejects_unknown_and_over_budget(tmp_path):
    p=tmp_path/"meter.json"
    meter={"attempts":[],"moss_crops":[],"mt_batches":[],"whole_moss":[]}
    c.save(p,meter)
    assert c.terminal_meter(p)==meter
    meter["whole_moss"]=[{"state":"unknown"}]
    c.save(p,meter)
    with pytest.raises(ValueError,match="Unknown"):
        c.terminal_meter(p)
    meter["whole_moss"]=[]
    meter["attempts"]=[{"state":"terminal","receipt":{"wall_s":601,"uncached_prompt_tokens":1,"output_tokens":1}}]
    c.save(p,meter)
    with pytest.raises(ValueError,match="budget"):
        c.terminal_meter(p)
