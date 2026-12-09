# Issue #73 — Slice 3 consolidated host qualification

## R0 — Contract and authority

Read this file, AGENTS.md, docs/ISSUE_73_STAGED_NARRATIVE.md in full.
The latter is the prospective operator-authorized refinement; original
docs/ISSUE_73_NARRATIVE_CONTEXT.md and Slice 2 handoffs are historical
protocols, not instructions to repeat that campaign. This handoff ends
at Central adjudication of all currently executable revised-design criteria.
No source implementation delegated. Antigravity CLI build-equivalent,
owner launch /workspace/nvidia-transcribe. Use Bash, quote all paths.
Existing issue/73 branch, no PR. Authority: read retained project files,
fresh detached scratch, repo tests, bounded owned local NInfer inference,
offline evidence preparation and one evidence-only remote commit.
Source/test/schema/CI/config edits forbidden; routine invocation, path,
environment binding and mechanical projection from exact retained
identities allowed. No new source extraction, ASR, MT, audio/video,
model download, service eviction, reference reading, external contact,
new labels by agent, protected holdout access, unrelated work,
source/test fixes, force push, merge, deployment, activation or closure.
Preserve all previous originals and owner checkout. Stop on authority,
source/ownership or unresolved attempt/lifecycle integrity failure.
Independent offline work and separately admitted safe recording work
may continue if a known terminal model-output limitation occurs.
No repeating calls for favorable outputs. Source defects return Central.

## R1 — Verify exact source and deterministic engineering

From owner launch verify origin fvanevski/nemovox and before owner
HEAD/tree/status/config plus current GPU and owned services. Set
HEAD_SHA, EXPECTED_TREE, INSTRUCTION_BLOB from kickoff literals.
Use actual prior evidence parent eac438fb76e4628c12317d3752ea1450e52e340a,
tree e0c4a811a6c400eff9748d6701b289477302ac96. Accepted main
a82103d8b38616b556eb6049073f96ccbf55c69c, tree
08f996eb2c4918b6f52d58c1fbf6def4fe0d0bc3.

    umask 077
    OWNER=/workspace/nvidia-transcribe
    MAIN=a82103d8b38616b556eb6049073f96ccbf55c69c
    PRIOR=eac438fb76e4628c12317d3752ea1450e52e340a
    RUN=$(mktemp -d /workspace/nemovox-73-s3.XXXXXXXX)
    CAND="$RUN/candidate"
    PY="$OWNER/.venv/bin/python"
    RES="$OWNER/configs/model-resources.local.json"
    OLD=/workspace/nemovox-73-s2-cont.zrDkIUge
    mkdir "$RUN/admission" "$RUN/evidence-private"
    git -C "$OWNER" fetch origin refs/heads/issue/73:refs/remotes/origin/issue/73 refs/heads/main:refs/remotes/origin/main
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/issue/73)" = "$HEAD_SHA"
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/main)" = "$MAIN"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA^{tree}")" = "$EXPECTED_TREE"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:.handoff/issue-73/slice-3.md")" = "$INSTRUCTION_BLOB"
    git -C "$OWNER" diff --name-status "$PRIOR" "$HEAD_SHA"
    git -C "$OWNER" worktree add --detach "$CAND" "$HEAD_SHA"
    cd "$CAND"
    export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
    git status --porcelain
    git diff --check "$MAIN" HEAD
    "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.staged_narrative_review as s, scripts.qualify_staged_narrative as q, scripts.staged_narrative_evidence as e; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert all(Path(m.__file__).resolve().is_relative_to(root/"scripts") for m in (s,q,e))'
    "$PY" -m compileall -q src scripts tests
    "$PY" -m pytest -q tests/test_staged_narrative_review.py
    "$PY" -m pytest -m "not gpu" -ra

Check each command and producer exit independently; retain complete logs
under RUN, no pipe masking. Exact diff from PRIOR must contain only new
scripts/staged_narrative_review.py, scripts/qualify_staged_narrative.py,
scripts/staged_narrative_evidence.py, tests/test_staged_narrative_review.py,
docs/ISSUE_73_STAGED_NARRATIVE.md and this handoff. All are additions.
No changes to production src, previous scripts/tests, web, workflows.
Prior 873/873 backend result historical; requalify current whole backend.
Prior frontend npm ci --offline/test/build and five disabled parity
artifacts reused by exact changed-path exclusion from PRIOR; do not
rerun unchanged frontend or disabled parity. Earlier Node26 vs workflow
Node22 caveat retained. Prior workflow target allowlist denied Central
dispatch; local fallback only, not Actions. No retry through other
credentials. Any failed required deterministic check blocks live; continue
independent offline recovery/admission. No source fixes by local agent.

## R2 — Recover prior evidence, no inference

Authenticate original continuation archive retained in OLD,
nemovox-73-slice2-continuation-private-evidence.tar.gz, 15039 bytes,
SHA256 d6117afa676951456f999e02f053e08c3b1d7f2ab7609d7ecb78ec68b0af90fd,
private manifest SHA256 7099380c1dfe315c8dbd7f479fb4c89f69e796dbf81033f20bc9a0f3b7b668ed.
Check prior public evidence identity. Run exact recovery on original
stratum directories OLD/fr-full and OLD/fr-bounded-1024:

    "$PY" -m scripts.staged_narrative_evidence recover --source-root "$CAND" --expected-commit "$HEAD_SHA" --prior-root "$OLD" --output "$RUN/evidence-private/prior-arc-recovery.json"

Original raw hashes and canonical plan/seal/catalog/receipt commitments
are encoded in the recovery script. A known exact relocation within
the prior scratch is allowed after verifying all file commitments;
do not copy/rebuild missing data or rerun old inference. Capture each
stratum's actual recovered geometry/overlap, owner links, finding
dimensions, decision/hash bindings and any BLOCKED result. No semantic
accuracy or actual narrative utilization inference from reason hashes.
Raw dialogue, generated arcs/reasons, prompt/response thought stay
host-only. Preserve original paths/receipts privately. Independent
catalog semantic sample remains ungraded unless a competent independent
human actually supplies grades. No old synthetic or French replay.

## R3 — Freeze retained full-episode inputs before live execution

Authenticate prior Slice 1 archive 16247 bytes SHA256
45d177be977fe9551d375f42f5bdb60014f9925f72ee444ea1346c976f374c63;
manifest a9b0e2637b5c2a4e5c818e8dd89d922136d2d5da0a8d0126272f3b1ee275d378;
retained-inventory.json 34747 bytes SHA256
0ecddb3c284374f3ce320d8d95afe2bf73d9bfb24269eb45e12a8be8734725f6.
Use the already retained private Slice 1 scratch/manifest and its
admitted output roots/locators, not a new library discovery. Reference
admission member SHA256
11371cfb8ebc33e27e792858bf73d3ee66d50efe1e4305ff0f2c4994713e9e71
binds exact media identity. Read only inventory/metadata, not destination
text. Exact checkpoint SHA256s and recording counts in runner RECORDINGS
and RETAINED_CHECKPOINTS; verify against inventory (all four are exposed
full episodes). Search only known admitted producer roots if original
file moved, e.g. rg --files --hidden "$ADMITTED_ROOT" -g
'translation-review.checkpoint.json'; use literal quoted patterns and
separately check exit. Use bounded known roots and no more than previously
inventoried 64 distinct checkpoints; prefer exact locators. Find matching
original translated.contract.json or retained source+primary contract
with actual machine_translated_text field, native source/time/speaker
and media identity; do not use refined.contract.json lacking primary,
old selected English or reconstruct/invent rows. A contract's exact
retained input identity must be justified by original producer linkage
and matching old request source/primary observations; the old checkpoint
is not used as a current review/label contract. Do not parse old model
reasons or select on outcomes. If multiple copies identical dedup by
raw SHA; choose deterministic lowest hash among eligible exact producer
copies before live. Candidate JA rec_04; ZH first admissible rec_11,
rec_12, rec_13; try remaining candidates only at offline admission
boundary. For rec_12 checkpoint priority as listed in runner, no new
proposals until both choices frozen. Maximum one JA and one ZH. If
either missing, run other eligible recording, not replace after
results. No short-FR fallback, new ASR/MT or protected holdout access.

For each exact retained input set assign ALIAS, CONTRACT, CKPT from the
authenticated paths. Compute hashes once and use original recorded
commitments where available; current hash alone is not origin proof.
Use the mechanical provenance envelope below, after verifying prior
archive/member/checkpoint and producer linkage (retain actual raw
identity evidence privately). No manual rewriting of contracts or
historical checkpoints.

    CSHA=$(sha256sum "$CONTRACT" | cut -d' ' -f1)
    KSHA=$(sha256sum "$CKPT" | cut -d' ' -f1)
    PROV="$RUN/admission/$ALIAS.provenance.json"
    PLAN="$RUN/admission/$ALIAS.plan.json"
    "$PY" - "$ALIAS" "$CSHA" "$KSHA" "$PROV" <<'PYCODE'
    import json,sys
    from pathlib import Path
    alias,cs,ks,p=sys.argv[1:]
    with Path(p).open("x",encoding="utf-8") as out:
        json.dump({"alias":alias,"contract_sha256":cs,
                   "retained_checkpoint_sha256":ks,
                   "source_origin":"retained_native_transcript_and_primary_mt",
                   "exposure":"development_exposed",
                   "retained_inventory_sha256":"0ecddb3c284374f3ce320d8d95afe2bf73d9bfb24269eb45e12a8be8734725f6"},out)
    PYCODE
    PSHA=$(sha256sum "$PROV" | cut -d' ' -f1)
    "$PY" -m scripts.qualify_staged_narrative prepare --source-root "$CAND" --expected-commit "$HEAD_SHA" --alias "$ALIAS" --contract "$CONTRACT" --contract-sha256 "$CSHA" --provenance "$PROV" --provenance-sha256 "$PSHA" --retained-checkpoint "$CKPT" --retained-checkpoint-sha256 "$KSHA" --plan "$PLAN"

Run heredoc without leading indentation; if a candidate has multiple
possible original pairs, use fresh admission leaves inside RUN, retain
each rejection, no overwrite. Routine shell/path recovery allowed;
do not edit admission rules. The prepare command validates exact
recording/source/primary and observed timing/speaker geometry binding,
script compatibility, full recording envelope and two six-owner
windows. Capture canonical plan_sha256 from actual successful output
as PLAN_SHA. Keep both selected sets of variables and exact original
file locators in a private admission manifest, including raw file and
canonical hashes, reasoned missing cells, exact checkpoint and observed
geometry denominator, origin proof. Freeze this manifest before any
live execution; no subsequent replacement or regeneration. No assertion
of acoustic language/fidelity from script compatibility. Missing
eligible natural input is a gap, not a reason to fabricate one.
R2 failure does not erase R3 independent admissibility.

## R4 — Native capability controls and revised experiment

Require R1 PASS. Check actual selected native role qwen4_local /
ninfer_qwen4, existing local config and assets, owned process/session
availability, no pending ambiguous attempt, disk and VRAM admission.
Config previously edf5889ded5090015e9d7024b8a77179a707f5e204e47786d2718936dc75ef8d.
Previous actual runtime fingerprint
0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598.
Fresh read-only runtime observation, e.g. from candidate cwd:

    "$PY" - "$RES" <<'PYCODE'
    import json,sys
    from nvidia_transcribe.model_resources import load_model_resources
    from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
    r=load_model_resources(sys.argv[1]).resolve("translation_review")
    assert r.adapter=="ninfer_qwen4"
    snap=Qwen4Snapshot.observe(r)
    print(json.dumps({"identity":snap.identity,"receipt":snap.receipt()}))
    PYCODE

Capture privately, compare actual model/config/engine identity to previous.
If material drift, stop affected live work for Central, no config edits,
downloads, fallback backend or eviction. No unqualified publisher/source
binding claims. Record before/during/after nvidia-smi observation and
owned release with actual sampling timestamps; peak sampled VRAM not
claimed continuous maximum. Do not read secret config values aloud.
Use existing managed lifecycle and native journal, no manual model server
launch. Four authored capability calls once:

    "$PY" -m scripts.qualify_staged_narrative controls --source-root "$CAND" --expected-commit "$HEAD_SHA" --model-resources "$RES" --output-dir "$RUN/controls" --confirm-live

Output leaf must be absent; preserve original producer exit and logs.
Expected source-anchored oracle and smoothing controls are defined in
protocol, not sent as expected answer labels. Model-mediated wrong or
unchanged choices are recorded, not reasons to rerun; if complete native
terminal receipts, valid owner/rank/veto and released runtime, continue
frozen natural cohort even if control quality is negative. On unresolved
transport, ownership/schema integrity defect, pending attempt or
lifecycle failure stop all affected live work. If structurally valid but
unavailable arc/known-terminal generation limitation, preserve partial
outcome; independent already-admitted recording may execute if resource
and integrity gates remain safe. No rerun after failed response.

For each selected frozen recording in order JA then ZH, restore exact
admission variables from the frozen manifest, check raw plan/contract/
checkpoint/provenance unchanged, actual plan canonical digest, runtime
and resource admission before acquiring. Execute once:

    OUT="$RUN/$ALIAS"
    "$PY" -m scripts.qualify_staged_narrative run --source-root "$CAND" --expected-commit "$HEAD_SHA" --alias "$ALIAS" --contract "$CONTRACT" --contract-sha256 "$CSHA" --provenance "$PROV" --provenance-sha256 "$PSHA" --retained-checkpoint "$CKPT" --retained-checkpoint-sha256 "$KSHA" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --model-resources "$RES" --output-dir "$OUT" --confirm-live

No manual extra calls. Max96 physical requests overall; 12 A + 34
staged per recording plus four controls. Capture actual physical count
even for incomplete stage and all original native correlation receipts.
No extra model-mediated checker. Maintain actual command exit and
elapsed and resource observations; don't equate completion code with
correct translation. Preserve existing raw original requests, schemas,
responses, reasoning when returned by provider, checkpoints, seals and
native start/done rows host-only; separate screened projection. Compare
actual runtime fingerprints across control and recordings, flag any
drift. C uses one primary arc only; B/C matched except arc; D only
fixed-pool veto/fallback. Report unavailable arc and no-candidate
owners, all-vetoed residuals and unresolved smoothing. Cost screen
diagnostic as specified; no new budget tuning.

## R5 — Offline replay, assessment readiness and evidence

For each completed recording, no inference:

    "$PY" -m scripts.staged_narrative_evidence project-run --source-root "$CAND" --expected-commit "$HEAD_SHA" --run-root "$OUT" --contract "$CONTRACT" --contract-sha256 "$CSHA" --plan-sha256 "$PLAN_SHA" --output "$RUN/$ALIAS-replay"

Replay owns absent output directory; no model acquisition/client or
HTTP request. Verify exact seal/plan/runtime, candidate owner identities,
request/schema/response transformation replay, A checkpoint binding,
B/C/D output selection, blinded package mapping. Its screened-projection.json
is transportable only after privacy inspection; other replay files raw
host-only. If any replay fails, preserve original and partial outputs,
mark required evidence FAIL/BLOCKED, no live rerun or fix. Record actual
arc spans/membership/anchor counts and hashes, exact per-owner rankings,
candidate allocation hashes, narrative-use claims and veto categories,
selected output hashes, smoothing neighbor relation and residuals,
native cost and denominators. Report actual code status vs semantic
observations separately. For controls provide equivalent screened
categorical rankings, choices, use IDs, mismatch, response IDs, receipt
and exact source/owner/invariant result, omit raw reasons/bases.
Retain hashes and private locations of both full blind-package and
separate mapping, and arc-assessment-questions.json, not raw dialogue in
archive. The executor must not grade its own outputs. Prior no human
independent labels and no professional provenance remain BLOCKED.
If genuinely preexisting independent human ratings of the exact new
questions are already lawfully provided without executor involvement,
validate exact assessor competence/independence/exposure attestation
and use (otherwise NOT_RUN, no contact or solicitation):

    "$PY" -m scripts.staged_narrative_evidence assess --source-root "$CAND" --expected-commit "$HEAD_SHA" --seal "$OUT/seal.json" --seal-sha256 "$SEAL_SHA" --plan "$PLAN" --questions "$OUT/assessment-questions.json" --mapping "$OUT/assessment-mapping.json" --ratings "$RATINGS" --output "$RUN/$ALIAS-assessment.json"

This scores only bound blinded ratings, not model self-evaluation.
Do not read destination reference subtitles or create professional-reference
grades. No re-use of old fixed-pair grades. No claim of independently
verified narrative accuracy or subtitle improvement without such
assessment. Record criterion-level limitations including no actual
rendering, exposed cohort, no protected heldout qualification, no
production integration, no shipping CI/review.

## R6 — Consolidated evidence delivery

E1 R exact source/tree/instruction, all actual commands/exits, focused
and full backend logs commitments, imports/compile/whitespace and
prior frontend/disabled parity scoped reuse with changed paths.
E2 R original flat-catalog recovery per stratum with exact hash/owner
geometry and findings projections; unavailable original stated, no
re-inference. E3 R input admission/selection freeze incl all four
predeclared aliases, exact source/primary/old checkpoint provenance,
geometry, window IDs, script, duration and missing reasons; host-only
paths and raw data. E4 R authored control physical receipts and expected
vs actual outcomes, structurally valid vs quality. E5 R each recording
full A/B/C/D result and offline replay proof, all actual native receipt
projections, exact owner/arc/candidate/rank/veto detail and cost
denominators; partial attempts not silently omitted. E6 R blinded
package/arc sample commitments and rating availability/assessment
disposition, no destination access, no self-grade. E7 R preservation
and resource lifecycle including baseline/peak sampled/after, previous
scratch/config/owner/holdout unchanged and actual no-mutation counts.
E8 R friction, evidence manifest, public/private privacy and integrity.
For each state PASS/FAIL/BLOCKED/NOT_RUN/PARTIAL/REUSED with exact
artifact and observation. Separate engineering, capability/elicitation,
independent quality, cost and promotion/direction. Record missing
originals and exact scope rather than fabricate a PASS.

One evidence-only commit, five new files ONLY under
.handoff/issue-73/evidence/slice-3/:
summary.json, checks.json, preservation.json, friction.yaml, manifest.json.
Public safe aggregate counts/rates/digests, exact source, scope, blockers,
private archive SHA/size/manifest. No media titles, dialogue, filenames
identifying media, raw native logs or private paths/secrets. Private
portable archive from explicitly screened detailed E1–E8 projections:
original recovery JSON, admission projections and freeze, controls
categorical/receipt projections, each replay screened-projection.json,
required partial terminal receipt projections if failed, assessment
readiness/digests and preservation. Opaque aliases/IDs only, no raw
dialogue, prompt/reason/hidden thought, reversible token arrays,
destination text, media, secrets or private library structure. Actual
raw host evidence, detailed logs, previous archive, blind questions
and mapping stay host-only. Do not include whole OUT/replay roots.
Use SHA256 and byte manifest for all included regular relative files,
safe nonduplicate members no symlinks/traversal, validate each hash,
manifest SHA, archive SHA/size, chmod 0600 under 0700 scratch.
Provide original exact receipts and decisive redacted log excerpts for
failures; no summaries substituted for missing required evidence.
Archive outside payload root. Missing artifacts explicit.

Before git publication verify complete staged inventory, diff and
privacy; no unrelated paths. From detached candidate after evidence
collection:
    git add -- .handoff/issue-73/evidence/slice-3
    git diff --cached --name-status
    git diff --cached --check
    git ls-remote origin refs/heads/issue/73
Require exact HEAD_SHA just before evidence commit/push, commit parent
HEAD_SHA, nonforce push HEAD:refs/heads/issue/73 once, remote readback,
fetch actual new object and verify exact parent/tree/manifest/files.
No source edits/PR/merge/deploy/closure; STALE on unexpected ref
movement, no rebase/force/retry without durable-state readback.
If publication/attachment unavailable, retain actual evidence and
report BLOCKED. Return terminal SLICE3=COMPLETE_FOR_CENTRAL_ADJUDICATION|
PARTIAL|FAIL|BLOCKED|STALE. Return TESTED_SOURCE_SHA, STARTING_TREE_IDENTITY,
INSTRUCTION_PATH, INSTRUCTION_BLOB, CONTROL_MAIN_SHA, GITHUB_EVIDENCE_ROOT,
GITHUB_EVIDENCE_COMMIT, GITHUB_EVIDENCE_TREE, GITHUB_EVIDENCE_PARENT,
EVIDENCE_PACKET_REQUIRED=yes, EVIDENCE_REQUIRED_ARTIFACTS,
EVIDENCE_INCLUDED_ARTIFACTS, EVIDENCE_MISSING_ARTIFACTS,
EVIDENCE_PRIVACY_CHECK, EVIDENCE_INTEGRITY_CHECK,
EVIDENCE_ARCHIVE_REQUIRED=yes, PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE=yes,
PRIVATE_ARCHIVE_UPLOAD_REQUIRED=yes, CENTRAL_REVIEW_ATTACHMENT_REQUIRED=yes,
EVIDENCE_ARCHIVE_STATUS, EVIDENCE_ARCHIVE_PATH, EVIDENCE_ARCHIVE_BYTES,
EVIDENCE_ARCHIVE_SHA256, EVIDENCE_MANIFEST, PRIVATE_MANIFEST_SHA256,
PUBLIC_MANIFEST_SHA256. E1–E8 and separate disposition, actual counts,
failures, limitations, deviations and canonical friction. Operator
attaches screened private archive to Central. Stop at adjudication.

COMMAND_SHAPE_FRICTION:
  encountered=<yes|no>
  events:
    - scenario=<short repository/task scenario key>
      requested_shape=<bounded sanitized requested command>
      effective_shape=<bounded actual command|same-as-requested|unknown>
      rewrite_provenance=<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>
      event_kind=<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>
      execution_effect=<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>
      correction_or_annotation=<bounded correction, decisive error or guard annotation>
      replacement_shape=<successful corrected command|none>
      recipe_reference=<GHDEV-10 recipe key|none>
      resource_reference=<plugin/repository resource|none>
      contract_conflict=<yes|no|uncertain>
      durable_gap_candidate=<yes|no|uncertain>
  omitted_sensitive_values=<yes|no>

Zero-event form:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
