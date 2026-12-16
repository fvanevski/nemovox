"""CPU-only preparation guard regression."""
import pytest
from scripts import prepare_issue101_novel as p


def test_frozen_source_preparation_reservation_bounds():
    ledger=p.Budget()
    for _ in range(3):
        ledger.asr_admit(90)
    assert ledger.asr_cap==12288
    with pytest.raises(ValueError):
        ledger.asr_admit(90)
    for _ in range(6):
        ledger.mt_admit(120)
    assert ledger.report()["mt_row_attempts_reserved"]==720
    with pytest.raises(ValueError):
        ledger.mt_admit(1)


def test_source_preparation_elapsed_guard_precedes_dispatch():
    ledger=p.Budget()
    ledger.started-=p.LIMITS["new_dispatch_elapsed_s"]+1
    with pytest.raises(ValueError):
        ledger.asr_admit(90)
    with pytest.raises(ValueError):
        ledger.mt_admit(1)
    assert ledger.asr==ledger.mt==0


def test_specialist_sequence_admits_primary_then_only_canonical_fallback():
    primary=object()
    fallback=object()
    resources={"primary_translation":primary,"fallback_translation":fallback}
    p.require_batch_sequence(primary,resources,0)
    p.require_batch_sequence(fallback,resources,1)
    for resource,count in ((fallback,0),(primary,1),(fallback,2),(object(),1)):
        with pytest.raises(ValueError):
            p.require_batch_sequence(resource,resources,count)
