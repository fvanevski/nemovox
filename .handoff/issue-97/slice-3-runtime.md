# Issue 97 Slice 3 — runtime continuity qualification

Central has implemented the versioned Qwen4 installation-continuity contract and the scoped physical preflight reuse route. This phase is an exact-head execution/handback, not a development delegation. Prior Slice 3 deterministic and physical-preflight results remain accepted at their original producing identity; the original native campaign was blocked before any native call. No outcome from that campaign is imputed to this one.

## Authority and boundaries

- Use the exact head, tree and instruction blob in the kickoff. Launch directory /workspace/nvidia-transcribe; owner checkout and deployed configuration must remain unchanged. Codex or Antigravity Build-equivalent (standing interoperability); OpenCode Build if used. Mechanical scratch/environment/command recovery only; no source, fixture, test, criterion, registry, model, firmware, filesystem or BIOS changes. Never substitute the diagnostic CoW model copy, restart unrelated services, download assets, evict another GPU workload, or hash the installed checkpoint for admission. Explicit historical integrity diagnostics are outside scope.
- Keep the historical blocked receipts. The new plan is a prospective admission under the authorized successor policy, not a retry of an unresolved attempt. Same operational identity across matched arms; actual installed checkpoint bytes and loaded weights are not attested.
- No natural acquisition, selection, ASR or MT in this phase: carry forward not_available and no natural generalization claim. Preserve original exposure inventory and parent observations. Central will adjudicate any later natural acquisition separately. No repeated physical-preflight experiment or previous semantic campaign.
- No PR, merge, deploy, issue closure or promotion. Only a single public-safe evidence commit under .handoff/issue-97/evidence/slice-3-runtime/ is authorized, after all private evidence is sealed. No raw dialogue, model/media, host secrets, or full private paths/registry in Git. If source/authority, substantive regression, unknown native attempt, actual installation drift, or release invariant fails, stop affected work; do not repair code or retry for favorable results. Complete admissible independent evidence and hand back.

## T1 — exact-head deterministic Verify

Run native Bash from the owner checkout, using the kickoff variables EXPECTED_HEAD, EXPECTED_TREE and INSTRUCTION_BLOB. Record commands, exits, versions and logs in the new private scratch root. No shell aliases/RTK wrappers for the commands below.

```bash
set -euo pipefail
umask 077
OWNER=/workspace/nvidia-transcribe
PY="$OWNER/.venv/bin/python"
git -C "$OWNER" fetch origin refs/heads/issue/97
test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$EXPECTED_HEAD"
test "$(git -C "$OWNER" rev-parse "$EXPECTED_HEAD^{tree}")" = "$EXPECTED_TREE"
test "$(git -C "$OWNER" rev-parse "$EXPECTED_HEAD:.handoff/issue-97/slice-3-runtime.md")" = "$INSTRUCTION_BLOB"
# No source differences after Central's reviewed runtime/preflight implementation.
git -C "$OWNER" diff --exit-code 169a2511472257560a34a17a6a680c9ebe863f33 "$EXPECTED_HEAD" -- src scripts tests
SCRATCH=$(mktemp -d /workspace/nemovox-97-runtime.XXXXXXXX)
mkdir -m 700 "$SCRATCH/tmp"
export TMPDIR="$SCRATCH/tmp"
git -C "$OWNER" worktree add --detach "$SCRATCH/worktree" "$EXPECTED_HEAD"
cd "$SCRATCH/worktree"
export PYTHONPATH=src:.
"$PY" -c 'from pathlib import Path; import nvidia_transcribe.qwen4_runtime as q, scripts.issue97_preflight as p, scripts.qualify_practical_review as r, scripts.qualify_issue97 as s; assert all(Path(m.__file__).resolve().is_relative_to(Path.cwd()) for m in (q,p,r,s))'
"$PY" -m compileall -q src scripts tests
git diff --check 3ad948410d042d87423e310bc44c9b76c47388b5 HEAD
"$PY" -m pytest -m "not gpu" -ra
```

Reuse an authenticated equivalent exact-head trusted backend Verify receipt if available, including full non-GPU suite and source binding; otherwise local execution above is the fallback. Preserve test count, failures/skips and full logs. Do not count the old 1201-test receipt as validation of the changed identity implementation. Verify no unrelated checkout changes. Any required failure blocks native execution.

## T2 — authenticate retained physical preflight; no new preflight run

```bash
OLD=/workspace/nemovox-97-a3.DtJOygrN
ARCHIVE="$OLD/nemovox-97-slice-3-private-evidence.tar.gz"
PRE="$OLD/preflight/preflight.json"
PRE_SHA=86b86fa5fb8545251c411736a03a33dacc9b6510aad4d7d10af528ac8ffc1fe6
OLD_PLAN="$OLD/plan/plan.json"
OLD_PLAN_SHA=e40f516d80001e1ef5081146c099d1ece0f6402ebe8261ef0870879ab6fde39b
REGISTRY=${NEMOVOX_MODEL_RESOURCES:-/workspace/nvidia-transcribe/configs/model-resources.local.json}
test "$(sha256sum "$REGISTRY" | cut -d' ' -f1)" = 16ed15f793c44070459ba8bd9afa07fd5ca0cfba49115585d8e268b7642eff30
"$PY" - "$PRE" "$PRE_SHA" "$OLD_PLAN" "$OLD_PLAN_SHA" <<'PY'
import sys
from scripts.issue97_preflight import stable_read, verify_artifacts
pre, digest, plan, plan_digest = sys.argv[1:]
p = stable_read(pre, digest)
verify_artifacts(pre, p)
old = stable_read(plan, plan_digest)
assert p["source_commit"] == "fb46ba5f993c4b5d63597a3a0be70594e72372e0"
assert p["physical_gate"] is True and len(p["cohorts"]) == 1
assert old["pairs"] == p["pairs"] and old["cohorts"] == p["cohorts"]
assert len(old["pairs"]) == 9 and old["native_natural_status"] == "not_available"
print("accepted preflight and old plan authenticated; no inference")
PY
```

If exact retained paths are missing, recover only the preflight subtree and plan/plan.json into a fresh private scratch directory from the original archive (SHA256 b014a514e61b53052108f15215feda9810e2d79359e5de5fad479ee53e766e8b, manifest SHA256 10d4f05b4d4597faf2894a0ebc3fd53f090e630337b9e09cbc27c470fee995b9). Validate regular unique safe member names, exact manifest membership, all member sizes/hashes before writing; update PRE/OLD_PLAN to the recovered paths. Do not overwrite the old directory or regenerate preflight. Preserve producer SHA, preflight digest, manifest digest d32c3fb6b01d6fceb3a4388de40ab3076def973a7e54cfe03ca766949a5118a8 and all 68 artifact commitments. Only reference accepted old evidence by identity; do not relabel it as a new exact-head preflight result. T3 natural status not_available.

## T4 — fresh bounded native campaign

After T1/T2 pass, prepare once, without natural-spec. This performs no inference. Validate the prospective plan against the accepted old plan (exact pairs/cohorts/arms/limits, registry and source binding). No checkpoint payload digest is required or permitted as a prerequisite. Installation continuity is mandatory.

```bash
"$PY" -m scripts.qualify_issue97 prepare --root "$PWD" --commit "$EXPECTED_HEAD" --registry "$REGISTRY" --preflight "$PRE" --preflight-sha256 "$PRE_SHA" --output "$SCRATCH/plan"
PLAN="$SCRATCH/plan/plan.json"
PLAN_SHA=$(sha256sum "$PLAN" | cut -d' ' -f1)
"$PY" - "$PLAN" "$PLAN_SHA" "$OLD_PLAN" "$OLD_PLAN_SHA" "$EXPECTED_HEAD" <<'PY'
import sys
from pathlib import Path
from scripts.issue97_preflight import stable_read
p = stable_read(sys.argv[1], sys.argv[2])
old = stable_read(sys.argv[3], sys.argv[4])
assert all(p[k] == old[k] for k in ("pairs", "cohorts", "arms", "limits", "registry_sha256", "preflight_sha256", "native_natural_status"))
assert p["source_commit"] == sys.argv[5]
assert p["preflight_source"]["producer_commit"] == old["source_commit"]
assert p["preflight_source"]["execution_commit"] == sys.argv[5]
assert p["preflight_source"]["mode"] == "accepted_runtime_only_reuse"
assert p["runtime"]["policy"] == "ninfer_qwen4_installation/v4"
files = p["runtime"]["files"]
c = files["checkpoint"]
assert c["identity_kind"] == "resolved_path_and_stat/v1"
assert c["content_verification"] == "not_performed" and "sha256" not in c
assert len(c["installation_identity"]) == 64 and c["bytes"] > 0
assert set(c["stat"]) == {"device","inode","bytes","mtime_ns","ctime_ns"}
assert len(files["engine"]["sha256"]) == len(files["config"]["sha256"]) == 64
import json
obs = json.loads((Path(sys.argv[1]).parent/"runtime-observation.json").read_text())
assert obs["status"] == "admitted" and obs["changed_components"] == []
assert obs["observations"] == [p["runtime"], p["runtime"]]
print("prospective plan bound; unchanged evaluation inputs and policy v4")
PY
"$PY" -m scripts.qualify_issue97 run --root "$PWD" --commit "$EXPECTED_HEAD" --registry "$REGISTRY" --preflight "$PRE" --preflight-sha256 "$PRE_SHA" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output "$SCRATCH/run" --confirm-live
```

Existing hard bounds: 24 matched physical calls, 12 realization calls, 600000 known uncached+output tokens, 5400 s total, 180 s per request, one owned client at a time. Preserve ordinary no-replay, ownership, effective request controls, source/MT, selected-output protections and release gates. A new observed installation may be admitted before this campaign, not changed within it. If prepare fails or runtime drift/unknown attempt occurs, no retries or further native work. Do not bypass, rewrite receipts, rehash checkpoint or restart the campaign. Preserve successful and failed calls. Independent Central semantic/physical adjudication follows; no agent favorable-result selection or local promotion.

## T5 — evidence and handback

Preserve original source/physical artifacts, old blocked plan, original archive, exposure inventory and receipts unchanged. Return a public-safe summary and an owner-private mode-0600 tar.gz in scratch with normalized unique safe paths, manifest of exact bytes/SHA256 and source commit/tree, archive SHA256/bytes/manifest SHA256 and member count. Include actual T1 logs/receipt; T2 authenticated commitments and T3 absence; T4 frozen plan, runtime observations, requests/responses/terminal receipts, native/cost ledger, decisions, realizations, canonical output and selected/delivered physical diagnostics, zero-call/resume/release/preservation receipts, and blinded grades/map materials if emitted. Include actual partial receipts and error evidence if blocked; no fabricated success, no new full checkpoint hash. Keep secrets, media, weights and unneeded raw host material out. Deliver the archive privately in conversation and state the exact path; public evidence commit contains only privacy-screened aggregate results, hashes, manifest and friction. Report exact carrier head/tree and changed paths; verify parent and readback. If Git write blocked, retain evidence locally and report, no alternate unauthorized mutation.

Return each T1/T2/T3/T4/T5 disposition, actual execution identity, native dispatched/settled/unknown/cost, preservation, release, exceptions and remaining blocker. Distinguish authored from executed and verified; no acceptance/merge/deployment assertion. Include actual friction events with all canonical fields (scenario, requested_shape, effective_shape, rewrite_provenance, event_kind, execution_effect, correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate). Empty form:

```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```
