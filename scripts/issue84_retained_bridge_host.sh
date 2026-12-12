#!/usr/bin/env bash
# Exact-head isolated execution. Prior media is read-only; no upstream work.
set -euo pipefail
umask 077
: "${OWNER:?}" "${WT:?}" "${PRIVATE:?}" "${BASE:?}" "${PREDECESSOR:?}" "${EXEC:?}" "${TREE:?}" "${RETAINED:?}" "${PRIOR_ARCHIVE:?}"
PY="$OWNER/.venv/bin/python"
STUDIO_PY="$OWNER/.venv-studio/bin/python"
cd "$WT"
test "$(pwd -P)" = "$WT"
test "$(git rev-parse HEAD)" = "$EXEC"
test "$(git rev-parse 'HEAD^{tree}')" = "$TREE"
test -z "$(git status --porcelain=v1 --untracked-files=all)"
test -x "$PY" && test -x "$STUDIO_PY"
case "$PRIVATE" in /tmp/nemovox-issue84-bc-*/private) ;; *) exit 2;; esac
test "$RETAINED" = "${PRIVATE%/private}/retained"
mkdir -p "$PRIVATE/checks" "$PRIVATE/identity"
export PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PLAN=b4a1b23d0a9e5c2ed887c16b26568597edb6a58df3417492da183b4dd7418260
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
args=(--root "$WT" --commit "$EXEC" --archive "$PRIOR_ARCHIVE" --retained "$RETAINED" --freeze "$PRIVATE/freeze.json")
checks=(whitespace unchanged-production primary-import studio-import compile shell-syntax primary-focused primary-full studio-full freeze)
imports='from pathlib import Path; import nvidia_transcribe, scripts.issue84_retained_bridge as b, scripts.issue84_media as m, scripts.qualify_issue84_final as q, scripts.issue84_packet as p; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert all(Path(x.__file__).resolve().is_relative_to(root/"scripts") for x in (b,m,q,p))'
case "${1:-}" in
validate)
    failed=0
    runcheck whitespace git diff --check "$BASE"...HEAD || failed=1
    runcheck unchanged-production git diff --exit-code "$PREDECESSOR" HEAD -- src web pyproject.toml .github configs AGENTS.md || failed=1
    runcheck primary-import "$PY" -c "$imports" || failed=1
    runcheck studio-import "$STUDIO_PY" -c "$imports" || failed=1
    runcheck compile "$PY" -m compileall -q src scripts tests || failed=1
    runcheck shell-syntax bash -n scripts/issue84_retained_bridge_host.sh || failed=1
    runcheck primary-focused "$PY" -m pytest tests/test_issue84_retained_bridge.py tests/test_issue84_final.py -q || failed=1
    runcheck primary-full "$PY" -m pytest -m 'not gpu' -ra || failed=1
    runcheck studio-full "$STUDIO_PY" -m pytest -m 'not gpu' -ra || failed=1
    runcheck freeze "$PY" -m scripts.issue84_retained_bridge freeze "${args[@]}" || failed=1
    if test "$failed" != 0; then state FAIL; exit 1; fi
    ;;
run)
    for check in "${checks[@]}"; do test "$(cat "$PRIVATE/checks/$check.exit")" = 0; done
    test ! -e "$PRIVATE/state.json" && test ! -e "$PRIVATE/bridge" && test ! -e "$PRIVATE/checks/bridge.command"
    registry=$(printenv NEMOVOX_MODEL_RESOURCES || :)
    if test -z "$registry"; then registry="$OWNER/configs/model-resources.local.json"; fi
    case "$registry" in /*) ;; *) registry="$OWNER/$registry";; esac
    REGISTRY=$(realpath -e "$registry")
    test -f "$REGISTRY"
    if ! runcheck gpu-before nvidia-smi; then state PARTIAL_BLOCKED; exit 1; fi
    live=0
    runcheck bridge "$PY" -m scripts.issue84_retained_bridge run "${args[@]}" --output "$PRIVATE/bridge" --registry "$REGISTRY" --confirm-live || live=1
    runcheck gpu-after-bridge nvidia-smi || live=1
    if test "$live" != 0; then state FAIL; exit 1; fi
    inventory='import json,sys; from pathlib import Path; from scripts.issue84_media import sha,write; root=Path(sys.argv[1]); paths=sorted(root.rglob("*")); assert all(not p.is_symlink() for p in paths); write(sys.argv[2],{p.relative_to(root).as_posix():sha(p) for p in paths if p.is_file()})'
    runcheck bridge-before "$PY" -c "$inventory" "$PRIVATE/bridge" "$PRIVATE/identity/bridge-before.json"
    runcheck bridge-replay "$PY" -m scripts.issue84_retained_bridge replay "${args[@]}" --output "$PRIVATE/bridge"
    runcheck bridge-after "$PY" -c "$inventory" "$PRIVATE/bridge" "$PRIVATE/identity/bridge-after.json"
    runcheck bridge-replay-parity cmp "$PRIVATE/identity/bridge-before.json" "$PRIVATE/identity/bridge-after.json"
    state DIAGNOSTIC_COMPLETE
    ;;
*) exit 2;;
esac
