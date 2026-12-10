# Issue #73 — Slice 4 integrated narrative situation-model qualification

## S0 — authority and acceptance boundary

Read AGENTS.md, docs/ISSUE_73_NARRATIVE_SITUATIONS.md (controlling prospective
Slice 4 protocol), .handoff/issue-73/slice-3-continuation.md C2 and
slice-3-contract-continuation.md D2–D5 for historical retained inputs.
Inspect the new scripts and tests. Prior instructions do not authorize
repeating old commands. This is one research campaign through Central
adjudication, not a production change, PR or deployment.

Prior evidence d3f804611679790cb72bcd41ab5833d7597412de, tree
ebc601ba9df686fd75574993584d676bf44e4853, sole parent tested source
65b58c5e211575a4d6b1e3cd86e169197260523c, tree
ac25096c798c5b23d205832b3549689856e3b5a8.
Main a82103d8b38616b556eb6049073f96ccbf55c69c, tree
08f996eb2c4918b6f52d58c1fbf6def4fe0d0bc3.
Prior 35 focused, 908 CPU non-GPU, 88 Studio PASS. Historical A completed
four native calls per episode, both catalogs failed length at8192.
Three historical selector controls and one smoothing control already
executed. Fourteen physical requests consumed. Preserve all, repeat none.

Antigravity CLI build-equivalent, caller-owned isolated candidate. Central
authored research contracts, bounded runner, scoring, tests and protocol.
Local role: actual host admission, Verify, native inference, offline replay,
screened evidence, bounded S6 technical remediation only. No substantive
delegation, new semantic/policy design, corpus discovery, ASR/MT, audiovisual
acquisition, destination reference/holdout access, model download, external
eviction, config/dependency/environment installation, production integration,
default change, rendering, PR/merge/deployment/closure.

## S1 — exact source and deterministic Verify

Set HEAD_SHA, EXPECTED_TREE, INSTRUCTION_BLOB, PROTOCOL_BLOB from kickoff.
Use Bash for quoted commands/arrays. Create fresh owner-only scratch:

    umask 077
    OWNER=/workspace/nvidia-transcribe
    MAIN=a82103d8b38616b556eb6049073f96ccbf55c69c
    PRIOR=d3f804611679790cb72bcd41ab5833d7597412de
    OLD_SOURCE=65b58c5e211575a4d6b1e3cd86e169197260523c
    FROZEN=/workspace/nemovox-73-s3.TFNPFYON
    PREV_CONT=/workspace/nemovox-73-s3-cont.EE6k7m0r
    PREV=/workspace/nemovox-73-s3-contract.WFJ8mTur
    PRIOR_ARCHIVE="$PREV/nemovox-73-slice3-contract-continuation-private-evidence.tar.gz"
    RUN=$(mktemp -d /workspace/nemovox-73-s4.XXXXXXXX)
    CAND="$RUN/candidate"
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    RES="$OWNER/configs/model-resources.local.json"
    mkdir "$RUN/evidence-private" "$RUN/logs" "$RUN/public"
    git -C "$OWNER" remote get-url origin
    git -C "$OWNER" fetch origin refs/heads/issue/73:refs/remotes/origin/issue/73 refs/heads/main:refs/remotes/origin/main
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/issue/73)" = "$HEAD_SHA"
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/main)" = "$MAIN"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA^{tree}")" = "$EXPECTED_TREE"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:.handoff/issue-73/slice-4.md")" = "$INSTRUCTION_BLOB"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:docs/ISSUE_73_NARRATIVE_SITUATIONS.md")" = "$PROTOCOL_BLOB"
    git -C "$OWNER" diff --name-status "$PRIOR" "$HEAD_SHA"
    git -C "$OWNER" worktree add --detach "$CAND" "$HEAD_SHA"
    cd "$CAND"
    export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
    git status --porcelain
    git diff --check "$MAIN" HEAD
    "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.narrative_situation as n, scripts.qualify_narrative_situation as q, scripts.staged_narrative_review as s, scripts.qualify_staged_narrative as p; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert all(Path(m.__file__).resolve().is_relative_to(root/"scripts") for m in (n,q,s,p))'
    "$STUDIO_PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.narrative_situation as n, scripts.qualify_narrative_situation as q, scripts.staged_narrative_review as s, scripts.qualify_staged_narrative as p; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert all(Path(m.__file__).resolve().is_relative_to(root/"scripts") for m in (n,q,s,p))'
    "$PY" -m compileall -q src scripts tests
    "$PY" -m pytest -q tests/test_narrative_situation.py tests/test_staged_narrative_review.py
    "$PY" -m pytest -m "not gpu" -ra
    "$STUDIO_PY" -m pytest -m "not gpu" -ra tests/*studio*
    git status --porcelain

Require actual zero exits and complete test denominators, not a hardcoded
count. Delta vs PRIOR: only five new files scripts/narrative_situation.py,
scripts/qualify_narrative_situation.py, tests/test_narrative_situation.py,
docs/ISSUE_73_NARRATIVE_SITUATIONS.md and this instruction. Reuse frontend
and five disabled-parity artifacts by exact path exclusion; no production,
src/web/config/workflow/dependency changes. Prior trusted Actions dispatch
for this branch not admitted; repository-native local fallback applies.
Capture real producer exits and complete private logs, e.g. if command >
"$LOG" 2>&1; then rc=0; else rc=$?; fi; printf 'PRODUCER_EXIT=%s\n' "$rc".
Do not take display/tail/tee exit as producer status. Gate failure blocks
live until allowed S6 correction or Central adjudication.

## S2 — retained A and exact frozen admission (CPU only)

Prior archive 13854 bytes SHA256
f654b3d09017dba114cd8f966ec4eecaf483b22efef8638e37b19712286f8cd5,
manifest SHA256 936e15fa9d39047f25833fe0380dbc2a8986c1352c11c559bd72d04fa8704bc3.
E5 member SHA256 4184300423be14a5afd3062a33514b18122cf0b6ea9eeb1a1ae10a0d23aeb977.
New admit command verifies archive/manifest/member commitments, actual
retained A checkpoint/report/selected bytes, unchanged source/primary and
unowned rows, baseline native receipts and terminal, offline
replay_comparisons, original failed catalog raw bytes/wire/terminal, original
plan and current q.plan equivalence. Do not call prepare, recover, old
controls or old run. Preserve old archives and evidence read-only.

Restore CONTRACT and CKPT from actual original frozen admission locator
receipt, not guessed paths. For each alias use
PROV="$FROZEN/admission/$ALIAS.provenance.json",
PLAN="$FROZEN/admission/$ALIAS.plan.json", PRIOR_RUN="$PREV/$ALIAS".
If actual leaf differs, recover only exact original matching size/SHA
within previous scratch/previously admitted producer roots by known name
and locator. No new inventory, candidate search or regeneration.
rec_04 contract2721412 SHA256 9d5bf0a5c1893dd870967ff26d86de234e839ed67938efb7a045ff3787719900;
retained checkpoint6596144 SHA256 599031953d6268f38837e0b7ac14f01eecd2680b35d2da741ed47ea67f98ee2f;
provenance f6ba012da59b491fe3ad79ffb4f3839b7d67a6321ef9240bea08a4b3f6e6f838;
plan canonical 10f1bfbd18a57819df8e40cd184c8a0b2946145a7c0c715d696a6e7a6a98f3b9.
rec_11 contract4487189 SHA256 6c4e660a4dc148174cab0be70516115705e9455d8d52c2431e1728a06573bcee;
retained checkpoint7376523 SHA256 28df72051a6af7ab0bde0e09f104478de2ec03f74e7d7675ac49a04b3f9188d0;
provenance 245338fbe79c25f9079d8505f2908fb871ca4471ff901ba11371d8c4a9ab6898;
plan canonical d73124eef536bad1fd42e1b5d5c3c7e83443e7d38bc3446dab49ff14c05936f4.
Raw plan and A/failed catalog commitments encoded in authenticated archive.
Persist actual per-alias paths host-only. From CAND, per alias:

    COMMON=(--source-root "$CAND" --expected-commit "$HEAD_SHA")
    INPUTS=(--alias "$ALIAS" --contract "$CONTRACT" --provenance "$PROV" --retained-checkpoint "$CKPT" --plan "$PLAN" --prior-run "$PRIOR_RUN" --prior-archive "$PRIOR_ARCHIVE")
    "$PY" -m scripts.qualify_narrative_situation admit "${COMMON[@]}" "${INPUTS[@]}" --output "$RUN/evidence-private/$ALIAS-admission.json"

Record E2 prior E2/E3/E4 and archive commitments, E3 actual replay, exact
counts, identities and retained failure. Missing original A evidence blocks
that alias, not synthetic or independent valid alias. No Arm A rerun.
Resolve purely mechanical adapter mismatches within S6, never semantic
discrepancy or actual integrity failures by weakening admission.

## S3 — fresh runtime and bounded host execution

Require S1 PASS, actual S2 admission for each natural alias. Historical
declared context262144, verify live. Config SHA256
edf5889ded5090015e9d7024b8a77179a707f5e204e47786d2718936dc75ef8d;
runtime fingerprint
0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598.
Check actual assets, engine/config/checkpoint identity, capacity/disk,
owner/service availability, no unresolved prior native attempts and VRAM.
Read-only precheck from CAND:

    sha256sum "$RES"
    "$PY" - "$RES" <<'PYCODE'
    import json,sys
    from nvidia_transcribe.model_resources import load_model_resources
    from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
    r=load_model_resources(sys.argv[1]).resolve("translation_review")
    assert r.adapter=="ninfer_qwen4"
    snap=Qwen4Snapshot.observe(r)
    print(json.dumps({"identity":snap.identity,"receipt":snap.receipt()}))
    PYCODE

Run heredoc without leading indentation. Capture private, compare exact
runtime/config. No secret configuration contents disclosed. Drift or unsafe
capacity stops affected work. Existing native ownership/journal only.
No manual server launch, eviction, model substitution or config edit.
Sample before/during/after using nvidia-smi
--query-gpu=timestamp,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits
at 2–5s cadence with own-only sampler. Report sampled peak, not continuous
hardware maximum, and actual release/pending/ownership proof.

Fresh synthetic reconciliation controls once:
    "$PY" -m scripts.qualify_narrative_situation controls "${COMMON[@]}" --model-resources "$RES" --output "$RUN/reconciliation-controls" --confirm-live

Exit0 complete observation, exit3 PARTIAL (known terminal model response
rejection or pure pre-request capacity guard), other exit unexpected
integration failure. Inspect native terminal, count, actual clean release.
Negative control semantics do not stop independent natural work; preserve
all outcomes, no retries or earlier control repetition.

For rec_04 then rec_11 restore S2 INPUTS for each actual alias and effective
HEAD_SHA/COMMON (including S6 correction if any). Fresh absent output:
    "$PY" -m scripts.qualify_narrative_situation run "${COMMON[@]}" "${INPUTS[@]}" --model-resources "$RES" --output "$RUN/$ALIAS" --confirm-live

Actual run retains run-identity.json, runtime.json, plan.json,
baseline-proof.json, stage *.intent/response/receipt.json, journal,
observation.json (complete or partial, no false successful seal), blinded
assessment/narrative-assessment questions and mappings, screened-projection.json.
No new A. Protocol N1 global1, N2 progressive3, N3 reconcile1,
generation2, fixed pairs <=24 selectors, <=6 smoothing =37 per episode.
Four fresh controls +74 natural=78 new maximum; 14+78=92 cumulative,
absolute96. Remaining4 not authorized for retries or extra cases.
Narrative/reconcile cap32768, other new16384; xhigh, thinking2048 for
narrative/reconcile/generation,1024 selectors/smoothing, temperature0,
no retry. Do not alter caps/schema to make provider accept. Preserve actual
completion and failure denominators, actual token/cost/lifecycle.

Only known terminal model response rejection or pure pre-request capacity
guard permits independent work within runner. No synthetic B substitution
or false successful treatment. Unexpected source/receipt/transport/
ownership/lifecycle failure stops affected live work; independent other
admitted alias may proceed only with source/runtime/ownership/journal
integrity and no shared blocker. Never re-infer for projection failure.

## S4 — offline reconstruction and assessment

For controls with terminal observation, offline:
    "$PY" -m scripts.qualify_narrative_situation project-controls "${COMMON[@]}" --run-root "$RUN/reconciliation-controls" --producer-commit "$CONTROL_PRODUCER_SHA" --output "$RUN/evidence-private/reconciliation-controls-projection.json"

CONTROL_PRODUCER_SHA from actual controls/run-identity.json. Per terminal
complete or partial natural observation restore INPUTS:
    "$PY" -m scripts.qualify_narrative_situation project "${COMMON[@]}" "${INPUTS[@]}" --run-root "$RUN/$ALIAS" --producer-commit "$RECORDING_PRODUCER_SHA" --output "$RUN/evidence-private/$ALIAS-projection.json"

Producer SHA from actual run-identity.json, not inferred from latest ref.
Replay reconstructs exact requests/schema/receipts/failures, prose
partition, nominations/revisions, fixed pool/rank/veto/selection/smoothing,
complete tracks and partial owner choices, package hashes and screened
projection. No GPU inference. On exporter failure preserve original
preimages and use S6 only; never rerun inference. Unexpected abort without
observation: preserve raw intents/outputs/receipts/journal and screened
partial actual receipt evidence, no fabricated success, explicitly missing
required criteria.

Independent quality absent unless actual competent blinded human grades
already supplied for exact packages. No self-grades/new assessor contact,
destination reference or protected holdout access. Preserve raw questions/
mapping separately host-only; provide commitments/readiness/scope. If
eligible actual labels exist, optional offline scoring:
    "$PY" -m scripts.qualify_narrative_situation score "${COMMON[@]}" --run-root "$RUN/$ALIAS" --producer-commit "$RECORDING_PRODUCER_SHA" --ratings "$RATINGS" --narrative-ratings "$NARRATIVE_RATINGS" --output "$RUN/evidence-private/$ALIAS-assessment.json"

Omit --narrative-ratings when absent. Attestation still needs independent
Central adjudication. No quality or promotion from hash/coverage correctness,
flips, control results or model self-reports. Report intrinsic boundary/
coverage/remote support, revision effects, actual candidate opportunity,
matched choice, use/veto/fallback, cost and limitations.

## S5 — evidence matrix and complete delivery

E1 deterministic exact source -> public checks.json, private logs and safe
actual exit/count/digest receipts -> S1 -> source/tree/actual interpreter/
import/exit, unaffected frontend/parity exclusion.
E2 history -> public checks.json prior references -> archive/member
commitments, prior E2/E4 findings -> original producer SHAs, no inference;
original preimages remain host-only.
E3 frozen A reuse -> private rec_04-admission.json, rec_11-admission.json
-> S2 admit -> exact plans, original A raw/replay/native receipts, selected
track commitments, old failed catalogs. Public counts only.
E4 reconciliation capability -> private reconciliation-controls-projection.json
-> S3 controls and S4 replay -> four synthetic initial/revised descriptions,
categorical revision, actual receipts/producer identity/negative or partial
results. Synthetic prose only after screening.
E5 natural diagnostic completion -> private rec_04-projection.json,
rec_11-projection.json -> S3 run and S4 project -> actual producer/plan/
runtime/observation, catalog membership/geometry, anchor commitments,
nomination/revision, pool hashes, per-owner rank/evidence/veto/choice,
smoother, matched comparisons, per-arm cost and receipts. Inspect actual
projection owners/catalogs/groups/failures/complete_tracks, comparisons,
native_receipts and cost; confirm all12 frozen owners or explicit missing.
No semantic entailment from source reference. No raw natural prose.
On unexpected abort screened partial actual receipts with missing reasons.
E6 assessment readiness -> private assessment-readiness.json -> actual
question/mapping hashes, complete/partial denominators, label availability;
optional genuine scores only if actual labels. Raw natural packages host-only.
E7 resource/preservation -> public preservation.json + private
runtime-lifecycle.json -> S3 actual runtime and sampled VRAM/ownership release,
pending/terminal, previous roots/archive and owner checkout preserved.
No secrets or raw config.
E8 delivery/friction -> public friction.yaml, manifest.json and private
manifest.json -> exact inventories/bytes/hashes/privacy screen, exact
remote evidence commit and independent readback; all omissions explicit.

Public root .handoff/issue-73/evidence/slice-4/ (summary.json, checks.json,
preservation.json, friction.yaml, manifest.json). One private screened
archive under RUN named nemovox-73-slice4-private-evidence.tar.gz (0600
under0700). Private adds only missing E3–E7 detailed evidence and safe
verification receipts not duplicated publicly. Include explicit missing
member reasons. Original dialogue/media/MT/candidate/prose, raw prompts,
thought/reason/basis, actual media titles/library paths/private locators,
secrets/token sequences/encoded raw content remain host-only. Screen every
member. Synthetic control text may be included if verified synthetic.
Manifest each regular member name/criterion/bytes/SHA256/producer+exporter
identity/privacy/limitations, excluding manifest itself. Archive outside
payload; unique regular relative members, no symlink/traversal/duplicates,
verify manifest equality and hashes/readback, external byte count/SHA256
and manifest SHA256. Public manifest binds private archive and all public
members except itself. No raw logs or private archive on GitHub.
One nonforce evidence-only commit on existing issue/73 from actual
effective head; verify exact remote precondition, parent/tree/five added
paths, independent readback and manifest. No blind mutation retry.
If publication blocked, safe private fallback and explicit gap; no new PR.

## S6 — bounded technical remediation

MECHANICAL_REMEDIATION=allowed; REMOTE_UPDATE=allowed for exact existing
issue branch; SEMANTIC_REMEDIATION=forbidden. D5-style Build may correct
demonstrated nonsemantic import/CLI/path/field/representation/receipt/
serialization/projection defects in the two new scripts or their new test
fixtures; narrowly mechanical blank-line formatting. Preserve original
failure and actual source/regression. Test assertion meaning/coverage,
source/owner partition, prompt and generated-field/semantic limits, all
evidence/identity checks, model invocations/budgets, controls, catalog/
revision policy, candidate/selection/smoothing/scoring and native lifecycle
must remain intact. Equivalent adapter encoding only with proof of same
admission contract and no changed model-facing meaning. Test fixture fix
only objectively wrong construction, never change expected behavior to pass.
No production edits/substantive development. Add regression and fresh S1
deterministic checks, inspect exact narrow diff and commit one nonforce
child with exact parent and readback before live. After live only offline
evidence-projection correction if original producer semantics and exact
wire unchanged; keep producer/exporter identities separate, re-export
originals, applicable deterministic gates. No live reruns. If new genuine
architecture/policy/source/validation/provider integration defect requires
substantive change, return Central and continue unaffected offline work.
No guard bypass, budget/evidence standard change or unauthorized mutation.

Return SLICE4=COMPLETE_FOR_CENTRAL_ADJUDICATION|PARTIAL|FAIL|BLOCKED|STALE.
Complete denotes terminal delivery for adjudication, not semantic success.
Return E1–E8 actual dispositions, producer exits, starting/effective
source/tree, actual per-run producer and exporter SHA/tree, main, protocol/
instruction blobs, prior evidence, native runtime/config, historical14/new/
cumulative physical count; separate engineering/capability/elicitation/
natural integration/independent quality/cost/research direction.
GITHUB_EVIDENCE_ROOT/COMMIT/TREE/PARENT, EVIDENCE_PACKET_REQUIRED,
TESTED_SOURCE_SHA, EVIDENCE_REQUIRED_ARTIFACTS, EVIDENCE_INCLUDED_ARTIFACTS,
EVIDENCE_MISSING_ARTIFACTS with reasons, EVIDENCE_PRIVACY_CHECK,
EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED,
PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE, PRIVATE_ARCHIVE_UPLOAD_REQUIRED,
CENTRAL_REVIEW_ATTACHMENT_REQUIRED, EVIDENCE_ARCHIVE_STATUS/PATH/BYTES/
SHA256, EVIDENCE_MANIFEST, PRIVATE_MANIFEST_SHA256, PUBLIC_MANIFEST_SHA256.
Operator attaches verified screened archive. Stop at Central adjudication.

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
COMMANDS_MATCH_HANDOFF=<yes|no>

Zero-event form:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
