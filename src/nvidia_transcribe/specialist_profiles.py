"""Explicit Hy-MT3 graph comparison profiles; never selected implicitly."""
from copy import deepcopy

from nvidia_transcribe.selected_models import MT, digest, require, selected_identity

GRAPH_MODES = ("FULL_AND_PIECEWISE", "FULL_DECODE_ONLY", "NONE")


def execution_settings(adapter, diagnostic_graph_mode=None):
    settings = deepcopy(MT[adapter]["settings"])
    if diagnostic_graph_mode is None:
        return settings
    require(adapter == "hy_mt3_worker" and diagnostic_graph_mode in GRAPH_MODES,
            "specialist_graph_diagnostic_profile")
    settings["compilation_config"]["cudagraph_mode"] = diagnostic_graph_mode
    if diagnostic_graph_mode == "NONE":
        settings["compilation_config"]["cudagraph_capture_sizes"] = []
    return settings


def execution_identity(adapter, diagnostic_graph_mode=None):
    identity = selected_identity(adapter)
    if diagnostic_graph_mode is None:
        return identity
    return digest({"purpose": "issue60-graph-comparison/v1", "selected_identity": identity,
                   "profile": diagnostic_graph_mode,
                   "settings": execution_settings(adapter, diagnostic_graph_mode)})
