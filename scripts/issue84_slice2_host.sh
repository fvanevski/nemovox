#!/usr/bin/env bash
# Caller supplies authenticated isolated worktree and a new private root.
set -euo pipefail
umask 077
: "${OWNER:?}" "${WT:?}" "${PRIVATE:?}" "${BASE:?}" "${PREDECESSOR:?}" "${EXEC:?}" "${TREE:?}"
PY="$OWNER/.venv/bin/python"
STUDIO_PY="$OWNER/.venv-studio/bin/python"
cd "$WT"
test "$(pwd -P)" = "$WT"
test "$(git rev-parse HEAD)" = "$EXEC"
test "$(git rev-parse HEAD^{tree})" = "$TREE"
test -z "$(git status --porcelain=v1 --untracked-files=all)"
test -x "$PY" && test -x "$STUDIO_PY"
case "$PRIVATE" in /tmp/nemovox-issue84-s2-*/private) ;; *) exit 2;; esac
mkdir -p "$PRIVATE/checks" "$PRIVATE/identity"
export PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PLAN=81c2f3141783a71bf06f35f0412525c154b4c2ed0f7f1d91097e27068a55b1e8
runcheck() {
    local name="$1" rc
    shift
    test ! -e "$PRIVATE/checks/$name.exit" && test ! -e "$PRIVATE/checks/$name.log" || return 98
    printf '%q ' "$@" > "$PRIVATE/checks/$name.command"
    printf '\n' >> "$PRIVATE/checks/$name.command"
    if { time -p "$@"; } > "$PRIVATE/checks/$name.log" 2>&1; then rc=0; else rc=$?; fi
    printf '%s\n' "$rc" > "$PRIVATE/checks/$name.exit"
    return "$rc"
}
state() {
    "$PY" -c 'import sys; from scripts.issue84_media import write; write(sys.argv[1], {"status":sys.argv[2],"plan_sha256":sys.argv[3]})' "$PRIVATE/state.json" "$1" "$PLAN"
}
checks=(whitespace unchanged-production primary-import studio-import compile shell-syntax primary-focused primary-full studio-full freeze)
imports='from pathlib import Path; import nvidia_transcribe, scripts.issue84_grounding as g, scripts.issue84_media as m, scripts.qualify_issue84_final as d, scripts.issue84_packet as p; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert all(Path(x.__file__).resolve().is_relative_to(root/"scripts") for x in (g,m,d,p))'
case "${1:-}" in
validate)
    failed=0
    runcheck whitespace git diff --check "$BASE"...HEAD || failed=1
    runcheck unchanged-production git diff --exit-code "$PREDECESSOR" HEAD -- src web pyproject.toml .github configs AGENTS.md || failed=1
    runcheck primary-import "$PY" -c "$imports" || failed=1
    runcheck studio-import "$STUDIO_PY" -c "$imports" || failed=1
    runcheck compile "$PY" -m compileall -q src scripts tests || failed=1
    runcheck shell-syntax bash -n scripts/issue84_slice2_host.sh || failed=1
    runcheck primary-focused "$PY" -m pytest tests/test_issue84_final.py -q || failed=1
    runcheck primary-full "$PY" -m pytest -m 'not gpu' -ra || failed=1
    runcheck studio-full "$STUDIO_PY" -m pytest -m 'not gpu' -ra || failed=1
    runcheck freeze "$PY" -m scripts.qualify_issue84_final check --root "$WT" --commit "$EXEC" --output "$PRIVATE/freeze.json" || failed=1
    if test "$failed" != 0; then state FAIL; exit 1; fi
    ;;
run)
    for check in "${checks[@]}"; do test "$(cat "$PRIVATE/checks/$check.exit")" = 0; done
    test ! -e "$PRIVATE/state.json" && test ! -e "$PRIVATE/controlled" && test ! -e "$PRIVATE/bridge"
    "$PY" -c 'import json,sys; from scripts.issue84_grounding import digest; x=json.load(open(sys.argv[1])); assert x["source"]["commit"]==sys.argv[2] and x["source"]["tree"]==sys.argv[3] and x["plan_sha256"]==digest(x["plan"])==sys.argv[4] and x["plan"]["physical_count"]==25' "$PRIVATE/freeze.json" "$EXEC" "$TREE" "$PLAN"
    registry=$(printenv NEMOVOX_MODEL_RESOURCES || :)
    if test -z "$registry"; then registry="$OWNER/configs/model-resources.local.json"; fi
    case "$registry" in /*) ;; *) registry="$OWNER/$registry";; esac
    REGISTRY=$(realpath -e "$registry")
    test -f "$REGISTRY"
    built=0
    runcheck media-build "$PY" -m scripts.issue84_media build --output "$PRIVATE/media" || built=1
    if ! runcheck gpu-before nvidia-smi; then state PARTIAL_BLOCKED; exit 1; fi
    control=0
    runcheck controlled "$PY" -m scripts.qualify_issue84_final controlled --root "$WT" --commit "$EXEC" --registry "$REGISTRY" --output "$PRIVATE/controlled" --confirm-live || control=1
    runcheck gpu-after-controlled nvidia-smi || control=1
    if test "$control" != 0; then state PARTIAL_BLOCKED; exit 1; fi
    tree_hashes() {
        (cd "$1" && find . -type f -print0 | sort -z | xargs -0 -r sha256sum)
    }
    replay_phase() {
        local name="$1"; shift
        tree_hashes "$PRIVATE/$name" > "$PRIVATE/identity/$name-before.sha256"
        runcheck "$name-replay" "$PY" -m scripts.qualify_issue84_final replay --root "$WT" --commit "$EXEC" --output "$PRIVATE/$name" "$@" || return 1
        tree_hashes "$PRIVATE/$name" > "$PRIVATE/identity/$name-after.sha256"
        runcheck "$name-replay-parity" cmp "$PRIVATE/identity/$name-before.sha256" "$PRIVATE/identity/$name-after.sha256" || return 1
    }
    if ! replay_phase controlled; then state PARTIAL_BLOCKED; exit 1; fi
    if test "$built" != 0; then state PARTIAL_BLOCKED; exit 1; fi
    prep=0
    runcheck media-prepare "$PY" -m scripts.issue84_media prepare --root "$WT" --commit "$EXEC" --media "$PRIVATE/media" --output "$PRIVATE/prepared" --registry "$REGISTRY" --confirm-live || prep=1
    runcheck gpu-after-preparation nvidia-smi || prep=1
    if test "$prep" != 0; then state PARTIAL_BLOCKED; exit 1; fi
    bridge=0
    runcheck bridge "$PY" -m scripts.qualify_issue84_final bridge --root "$WT" --commit "$EXEC" --registry "$REGISTRY" --media "$PRIVATE/media" --prepared "$PRIVATE/prepared" --output "$PRIVATE/bridge" --confirm-live || bridge=1
    runcheck gpu-after-bridge nvidia-smi || bridge=1
    if test "$bridge" != 0; then state PARTIAL_BLOCKED; exit 1; fi
    if ! "$PY" -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="DIAGNOSTIC_COMPLETE"' "$PRIVATE/bridge/summary.json"; then state PARTIAL_BLOCKED; exit 1; fi
    if ! replay_phase bridge --media "$PRIVATE/media" --prepared "$PRIVATE/prepared"; then state PARTIAL_BLOCKED; exit 1; fi
    if "$PY" -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); b=json.load(open(p/"media/index.json")); a=json.load(open(p/"prepared/index.json")); q=json.load(open(p/"bridge/grounding/plan.json")); assert len(b["clips"])==3 and all(x["status"]=="BUILT" for x in b["clips"]) and len(a["clips"])==3 and all(x["status"]=="PREPARED" for x in a["clips"]) and len(q["cases"])==3' "$PRIVATE"; then
        state DIAGNOSTIC_COMPLETE
    else
        state PARTIAL_BLOCKED
    fi
    ;;
*) printf '%s\n' 'Use validate or run; no other route' >&2; exit 2;;
esac
