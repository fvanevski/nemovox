# Issue 82 — Slice 1: bounded advisory admission and retained-input preparation

Central-owned candidate. Apply current AGENTS.md, issues #80/#82, and the accepted
#81 nonpromotion disposition. Start from the kickoff's exact branch head/tree
and instruction blob. Accepted main is 70e8387c740d637087a8520e2104c2af38210986,
tree 658e2397d9a61be8e60013967402288d30fcbd41. #81 retained evidence head
d5bc1a91407b7f0bc5d7598601510c9cb62cc4bf remains read-only. No #81 code transplant.

This slice implements a narrowly isolated, explicit default-off malformed-discourse
quarantine. It preserves the native proposal and its independent comparison
requirements; only individual malformed records in a present bounded advisory
list may be withheld. Essential ownership, caption citations, evidence nomination,
terminal response, reference support, actual vetoes and existing selection remain
binding. No general realization or third-candidate repair has yet been implemented.
The retained private actual decision inputs could not be accessed by Central in
the current conversation. Collect and authenticate them so Central can design the
remaining intervention on actual inputs rather than invent a new prompt or repair
policy from exposed outcomes. No scored inference in this slice, no new ASR, MT,
vision, acoustic acquisition, new model, reference answer injection or service change.
This is a real input-availability/design boundary, not acceptance of A1–A8.

## Authority

LOCAL_AGENT_PRIMARY=build
LOCAL_AGENT_HARNESS=codex
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
SOURCE_REMOTE_UPDATE=allowed
EVIDENCE_REMOTE_UPDATE=allowed
EVIDENCE_ROOT=.handoff/issue-82/evidence/slice-1
EVIDENCE_PACKET_REQUIRED=yes
PRIVATE_ARCHIVE_UPLOAD_REQUIRED=yes

Receipt actual harness/version; Codex and Antigravity are interchangeable.
This delivered contract authorizes all declared ordinary steps; no reapproval.
Routine shell, paths, import binding and isolated scratch repairs allowed.
Source repair is limited to deterministic semantics-preserving mechanical fixes
to the Central-authored files in this candidate's complete delta. No new feature,
test assertion change, expected value change, source semantic redesign, schema
or validation/control change, dependency change, PR, merge, deploy, close,
unrelated service eviction, force push, rebase or destructive operation. A
source defect requiring a semantic decision is a Central blocker; continue
independent admissible evidence work. Do not change prior archives or owner
checkout. Preserve failed observations.

## T1 — authenticated isolated source

Verify the launch workdir /workspace/nvidia-transcribe and actual canonical
origin fvanevski/nemovox. Honor active RTK route from first command; on Codex
use rtk proxy git/python/bash for raw evidence only where the live hook
requires it. No bypass of denied authority. Kickoff supplies TARGET, TREE,
INSTRUCTION_PATH and INSTRUCTION_BLOB.

~~~bash
OWNER=/workspace/nvidia-transcribe
BRANCH=issue/82
umask 077
SCRATCH="$(mktemp -d /tmp/nemovox-82-s1.XXXXXXXX)"
chmod 700 "$SCRATCH"
WT="$SCRATCH/candidate"
git -C "$OWNER" remote get-url origin
# Confirm canonical repository before proceeding. Run the next commands in Bash.
# Stop on any nonzero exit; do not create the worktree after failed proof.
git -C "$OWNER" fetch origin refs/heads/issue/82 &&
  test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$TARGET" &&
  test "$(git -C "$OWNER" ls-remote --exit-code origin refs/heads/issue/82 | cut -f1)" = "$TARGET" &&
  git -C "$OWNER" cat-file -e "$TARGET^{commit}" &&
  test "$(git -C "$OWNER" rev-parse "$TARGET^{tree}")" = "$TREE" &&
  test "$(git -C "$OWNER" rev-parse "$TARGET:$INSTRUCTION_PATH")" = "$INSTRUCTION_BLOB" &&
  git -C "$OWNER" worktree add --detach "$WT" "$TARGET"
cd "$WT"
git rev-parse HEAD
git rev-parse 'HEAD^{tree}'
git status --short
git diff --check 70e8387c740d637087a8520e2104c2af38210986...HEAD
git diff --name-status 70e8387c740d637087a8520e2104c2af38210986 HEAD
PY="$OWNER/.venv/bin/python"
STUDIO_PY="$OWNER/.venv-studio/bin/python"
export PYTHONPATH="$WT/src:$WT"
mkdir "$SCRATCH/verify"
~~~

Compare FETCH_HEAD, remote, commit, tree, blob and full diff to kickoff and
Central scope before running. Expected complete main-to-candidate inventory:
.handoff/issue-82/slice-1.md, README.md, docs/model-resources/SEMANTIC_CONTROLS.md,
web/README.md, src/nvidia_transcribe/semantic_processing.py,
src/nvidia_transcribe/translation_review.py, tests/test_recording_review.py,
scripts/prepare_realization_evidence.py, tests/test_prepare_realization_evidence.py. Stop STALE on ref movement, BLOCKED on authority
conflict. No environment replacement; use actual owner interpreters, repeat
bindings per shell or preserve them in one authorized shell. No .env needed
for this offline task; do not read/print registry or credentials. Before
execution confirm exact candidate imports:

~~~bash
for P in "$PY" "$STUDIO_PY"; do
  "$P" -c 'from pathlib import Path; import nvidia_transcribe as n; import scripts.prepare_realization_evidence as e; r=Path.cwd(); assert Path(n.__file__).resolve().is_relative_to(r/"src"); assert Path(e.__file__).resolve().is_relative_to(r/"scripts"); print(n.__file__,e.__file__)'
done
"$PY" -m compileall -q src scripts tests
"$PY" -m pytest -ra tests/test_recording_review.py tests/test_translation_review.py tests/test_semantic_processing.py tests/test_prepare_realization_evidence.py
"$STUDIO_PY" -m pytest -ra tests/test_studio_api.py tests/test_studio_export_api.py tests/test_offline_rerender.py
~~~

Central consumes trusted exact-head workflow Verify if available. Do not
duplicate an equivalent green full suite. If Central has established
Actions unavailable/non-equivalent or not executed, run the repository-native
fallback with exact current source and these two interpreters:

~~~bash
"$PY" -m pytest -m 'not gpu' -ra
"$STUDIO_PY" -m pytest -m 'not gpu' -ra
~~~

For each actual command capture separate logs, exit status, count/skips and
runtime/import identities. No green display command standing in for producer.
If mechanical correction needed, consolidate once, inspect complete diff,
rerun cheap checks, confirm remote exact parent, commit non-force once and
read back. Rebind execution to changed exact SHA/tree; precommit results stale
for affected source. No semantic repair. If full Verify is not available,
report the precise remaining deterministic gap. Evidence collection does not
require inference or green semantic tests.

## T2 — recover already-retained exact inputs, no model calls

Locate original paired audit and #81 five private archives through their
existing handback paths (known prior slice2/slice3 names
nemovox-issue81-slice2-private.tar.gz and nemovox-issue81-slice3-private.tar.gz).
No broad home/library scan. If relocation is necessary, use bounded
rg --files --hidden "$OWNER/outputs" -g '*.tar.gz' and existing handback
locations; compare actual sha256sum to SPECS in the staged producer. Use only
the matched archives; unknown/missing identity is explicit missingness, not
permission for regeneration. All archive and manifest commitments and member
counts are pinned in scripts/prepare_realization_evidence.py. The separate
paired audit has unverified historical executing source; do not relabel.
Do not rerun prior #81 campaigns or extract into their original roots.

Set shell variables PAIRED, S1, S2, S3, S4, CONT to the actual known paths.
Build arguments only for located archives, using Bash arrays and quoting.
Leave output leaf absent:

~~~bash
cd "$WT"
args=()
for binding in "paired=${PAIRED:-}" "slice1=${S1:-}" "slice2=${S2:-}" "slice3=${S3:-}" "slice4=${S4:-}" "continuation=${CONT:-}"; do
  if [ -n "${binding#*=}" ]; then args+=(--archive "$binding"); fi
done
if "$PY" -m scripts.prepare_realization_evidence "${args[@]}" --output "$SCRATCH/prepared" >"$SCRATCH/preparation.log" 2>&1; then rc=0; else rc=$?; fi
printf 'PREPARATION_EXIT=%s\n' "$rc"
~~~

Exit 0 means archive authentication complete, 2 means explicit missing/blocked
archive(s), not semantic failure. Retain both. A different failure or missing
output requires native diagnostics, not relaxed archive validation. Producer
verifies all original members, copies only selected exact decision/source/
advisory/MT/checkpoint and prior assessment files, never media. It does not
assert those files establish semantic truth, actual reuse, or a scored cohort.
Inspect private-index.json and selected records for actual proposal,
comparison, source-caption and advisory MT availability; return counts and
missingness by role without scoring or interpreting dialogue. If essential
retained request/response is absent, report exact missing original member
or field. Do not construct synthetic stand-ins for actual evidence.
References and prior answer keys remain strictly private and separate from
future generation input. No GPU commands or service mutation required.

For independent natural controls, report availability only, using previously
admitted retained source/MT job inventories, not a new corpus search or
inference. List at most three previously unexposed candidate original recordings
(if any), one per FR/JA/ZH, with actual source/MT contract/checkpoint digests,
parent original/media lineage evidence and complete exposure-search scope.
Independence unknown remains unknown; #81 cases and paired audit are exposed.
Record whether retained owner-bound visual observations exist, no-caption
status if actually established, and why any control is unavailable. Do not
freeze a scored cohort or choose an answer key. Central will select and freeze
using this evidence before any model request. No new acquisition authority.

## T3 — packet and stop

| Criterion | Required artifact / observation | Identity/comparison | Privacy |
|---|---|---|---|
| A4 structural candidate | exact test logs, compile/import/exit, source diff, valid/invalid/terminal/quarantine/continuation tests | current executing SHA/tree; no additional calls on exercised mock path; false omitted config | logs private, aggregate public |
| A5 subset | focused and trusted or local fallback Verify receipts | exact head, ordinary/default tests, Studio backend consumers; no actual GPU claims | screened counts/private logs |
| A1/A2/A3/A6 preparation | producer exact command/exit, private-index.json, screened-summary.json and copied retained originals | pinned original archive/manifest/member hashes, producer identity, missingness; no scored execution | raw private only |
| A7 | pre/post source/worktree and no model/service execution attestation | no inference or deployment requested/executed | screened |
| A8 | private natural-control availability inventory and evidence presence report | distinguish exposure and synthetic from independent natural | raw private |
| Publication | public packet manifest, private archive manifest, hashes, exact parent/readback | immutable execution head separate from carrier commit | both |

Supporting: local harness/friction evidence, current source/test versions, absence
of new host model attempts as task-level observation (no claim of independent
device-wide service quiescence).

Seal private tar.gz with selected original bytes, private-index.json, actual
natural availability record, preparation/Verify logs/exit and evidence
manifest (every relative payload path, byte count, SHA256; regular files only).
Exclude media, raw unrelated logs, credentials, models, venvs and complete
duplicate original archives. Verify every member and retain private originals.
Return path, bytes, archive SHA256, manifest SHA256, count. Operator uploads
the private archive in conversation; no raw dialogue, reference, host paths,
or model receipts on GitHub. Screen outputs before publication. If required
private evidence cannot be safely delivered, report explicit blocker.

Publish one evidence-only commit on issue/82 containing only:
.handoff/issue-82/evidence/slice-1/summary.json
.handoff/issue-82/evidence/slice-1/checks.json
.handoff/issue-82/evidence/slice-1/friction.yaml
.handoff/issue-82/evidence/slice-1/manifest.json

Summary contains screened aggregate archive statuses, counts, private
archive commitments, actual source/head/tree, A4/A5 results and explicit
pending A1–A3/A6–A8. Manifest binds other three files; Git object tree binds
manifest. Check complete staged paths; remote exact execution parent
immediately before ordinary non-force push; read back commit/parent/tree,
ref and all four exact files. No additional PR; never resolve a stale ref
by force or rebase. If push outcome ambiguous read authoritative state
before retry; stop on unknown. Remove only clean disposable worktree if safe;
preserve scratch/private archive. Return SOURCE_REMOTE_UPDATE result,
EVIDENCE_REMOTE_UPDATE result, exact identities, deviations/diff/reason,
per-criterion PASS/FAIL/BLOCKED/NOT_EVALUATED, required vs missing evidence,
private delivery, no inference and residuals. Stop after one campaign.
Central owns all semantic repair and next experiment design.

Canonical GHDEV-10 friction block for nonempty events:

~~~text
COMMAND_SHAPE_FRICTION:
  encountered=<yes|no>
  events:
    - scenario=<short repository/task scenario key>
      requested_shape=<bounded command/invocation shape submitted by the agent/tool call, sanitized of secrets>
      effective_shape=<bounded post-hook/runtime command actually executed or rejected|same-as-requested|unknown>
      rewrite_provenance=<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>
      event_kind=<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>
      execution_effect=<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>
      correction_or_annotation=<bounded correction code, decisive error, or guard annotation text>
      replacement_shape=<successful corrected requested/effective shape|none>
      recipe_reference=<GHDEV-10 recipe key used|none>
      resource_reference=<plugin/repository resource used to recover|none>
      contract_conflict=<yes|no|uncertain>
      durable_gap_candidate=<yes|no|uncertain>
  omitted_sensitive_values=<yes|no>
~~~

Empty form:

~~~yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
~~~

Record deviations independently of substantive disposition. No new semantic
design delegated. Terminal: PREPARED_FOR_CENTRAL or PARTIAL_BLOCKED with
exact retained evidence. No issue acceptance, promotion or closure.
