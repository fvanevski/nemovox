"""Graph-mode probes cannot mutate or impersonate production settings."""
from copy import deepcopy
import pytest

from nvidia_transcribe.selected_models import MT, selected_identity
from nvidia_transcribe.specialist_profiles import GRAPH_MODES, execution_identity, execution_settings
from nvidia_transcribe.specialist_translation import batch_receipt


def test_modes_change_only_graph_settings_and_do_not_mutate_selected_contract():
    original = deepcopy(MT)
    adapter = "hy_mt3_worker"
    normal = execution_settings(adapter)
    assert normal == original[adapter]["settings"]
    assert execution_settings(adapter, GRAPH_MODES[0]) == normal
    for mode in GRAPH_MODES:
        settings = execution_settings(adapter, mode)
        graph = settings.pop("compilation_config")
        assert settings == {k:v for k,v in normal.items() if k != "compilation_config"}
        assert graph["cudagraph_mode"] == mode
        assert graph["cudagraph_capture_sizes"] == ([] if mode == "NONE" else [1, 2, 4])
    assert MT == original


def test_diagnostic_receipts_cannot_enter_normal_translation():
    adapter = "hy_mt3_worker"
    original = selected_identity(adapter)
    identities = [execution_identity(adapter, m) for m in GRAPH_MODES]
    assert len(set(identities)) == 3 and original not in identities
    assert execution_identity(adapter) == original
    for mode, identity in zip(GRAPH_MODES, identities, strict=True):
        # Rejection must occur at the identity gate even for the diagnostic
        # FULL_AND_PIECEWISE arm, whose submitted settings match production.
        with pytest.raises(ValueError, match="specialist_batch_binding"):
            batch_receipt(adapter, {"identity": identity,
                                    "settings": execution_settings(adapter, mode)})
    with pytest.raises(ValueError, match="diagnostic_profile"):
        execution_settings(adapter, "eager")
    with pytest.raises(ValueError, match="diagnostic_profile"):
        execution_settings("plamo_worker", "NONE")

