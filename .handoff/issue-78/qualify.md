# Issue 78 single bounded natural qualification

Use docs/ISSUE_78_PRACTICAL_QUALIFICATION.md as the frozen protocol. Do not edit production, create another PR, run another research campaign, regenerate upstream ASR/MT except the bounded pre-comparison preparation authorized below, or deploy. Central owns code, evidence adjudication and PR review. The kickoff pins exact candidate commit/tree and this file. Current accepted main is 1bc9628dd40206ab68d3373ee86da080c0530d6a. Use the existing owner checkout /workspace/nvidia-transcribe and its .venv/bin/python; no installs, model downloads or changes to services. Ordinary reversible scratch/worktree setup and read-only host inspection authorized. Resolve live harness before launch. If runtime coexistence requires exit, do not bypass resource ownership.

## Admission and preparation

Use a private fresh root; commands below Bash, run in a child shell or equivalent agent shell. Set TARGET to the exact kickoff value (do not discover a moving target). Fetch before object proof, verify remote and actual clean detached tree. Verify accepted main ref still matches, no overlapping production job/writer or inference owner, cooperative lock/selected journal and port 8001 available, actual GPU capacity. Studio may remain running idle. No evictions or unrelated service changes. Authenticate exact effective migrated model registry from the accepted running consumer, pass that path explicitly; freeze the actual registry digest; rolling Qwen4 bytes or configured relocation are permitted before scored-plan freeze. Preserve canonical bindings for ASR/MT and the owned Qwen4 resource. If required admission fails, stop before inference, preserve evidence; no automatic repair of production. Verify exact-head trusted Actions success before model execution. No repeat of full CI locally.

```bash
set -euo pipefail
umask 077
OWNER=/workspace/nvidia-transcribe
TARGET=<EXACT_KICKOFF_COMMIT>
git -C "$OWNER" fetch origin main issue/78
test "$(git -C "$OWNER" rev-parse refs/remotes/origin/issue/78)" = "$TARGET"
test "$(git -C "$OWNER" rev-parse refs/remotes/origin/main)" = 1bc9628dd40206ab68d3373ee86da080c0530d6a
RUN=$(mktemp -d /workspace/nemovox-78-qualify.XXXXXXXX)
git -C "$OWNER" worktree add --detach "$RUN/candidate" "$TARGET"
test "$(git -C "$RUN/candidate" rev-parse HEAD)" = "$TARGET"
git -C "$RUN/candidate" status --porcelain
PY="$OWNER/.venv/bin/python"
cd "$RUN/candidate"
export PYTHONPATH="$RUN/candidate/src:$RUN/candidate"
export PYTHONDONTWRITEBYTECODE=1
```

Reuse the prior blocked handback and authenticated retained inventories; do not repeat the publication recovery or broad retained-job audit. The four missing JA records and legacy Riva ZH/JA admission failures are already established; use the corrective preparation below. Inspect actual retained accepted natural jobs and prior frozen cohort manifests/ledgers (including all #73 natural rec_04/rec_11 and earlier natural development inputs, not merely aliases). No library-wide media scan. Construct private $RUN/inventory.json before any inference. Use exact parent hashes and actual receipt/lineage digest evidence, not filenames/guessed independence. Schema:

```json
{"schema":"nemovox-78-practical-qualification/v1","scope":"actual bounded exposure inventory sources and coverage","exposure_inventory_complete":true,"exposed":[{"parent_media_sha256":"64 hex","evidence_sha256":"64 hex"}],"inputs":[{"language":"ja","contract":"/actual/retained/translated.contract.json","contract_sha256":"64 hex","checkpoint":"/actual/retained/specialist-MT-checkpoint.json","checkpoint_sha256":"64 hex","media":"/actual/original/media","media_sha256":"64 hex","parent_media_sha256":"same original media hash","lineage":"original_recording","lineage_evidence_sha256":"64 hex"}]}
```

The example placeholders are not evidence. Inventory all admissible originals in the bounded retained-job scope, including ZH and FR if available. Use actual MT checkpoint, not translation-review checkpoint. Unknown lineage/exposure -> omit with reason, set completeness false if required exposure inventory unavailable. Preserve evidence files privately and return screened identity/coverage summary including excluded cases and actual evidence commitments, no paths or raw media. No source/MT regeneration except the bounded missing-language preparation. Freeze scope and source identities prior to prepare.

### Frozen input selection and bounded preparation

Authenticate the latest blocked archive SHA256
714a7c3b1dc747603935a24c7307940f4b52c4a0ea1c7986917570c4ecbd9d26
(5524 bytes), previous root /workspace/nemovox-78-qualify.kfVVAMjr,
and its admission-and-blocker.json digest
fd6c2a8a4e18ed589c3164a463355e64b40048fcd8bf529ef0c8eb1e2d529798.
Earlier archive f1c439647d4d9a9598c68530bdbf959d64a5ac717917dfd6480de2d7efa85e77
(3710 bytes) remains valid. Both zero calls. Reuse private original inventory
and known exposure/lineage evidence; no renewed missing JA recovery or
broad retained-job search. The four historical JA jobs are disqualified
(missing and Riva/development fixtures); FR unavailable in bounded retained
scope, no fresh FR. Include full exposed parent hashes, not just clip hashes.
Reject issue #60 derived crop fd9b014c48cf5c47e78587dbea3fe808990f8bfcb4957c9c2aa97f838b10f8c4.

The existing ZH original (job 41a6a738cd654e1ebd93d79181153ab0,
ff34f364516c28637cbd5a26b33ab0e8a7d814925c8095bd390052101626bbcd)
has verified bytes but incompatible Riva MT. Confirm original parent and
independence from all prior development/exposed material, actual language,
duration and stream; if eligible prefer this original for fresh canonical
preparation. Otherwise select another independent ZH original. JA requires
one independent original if no canonically admissible retained one exists.
For each missing language consider at most eight specifically identified
accessible files (including nominated ZH), no downloads/broad searches,
prefer operator-designated eligible original otherwise ascending full digest.
No target English, reference or model outcome inspection. Record all
considered identities, eligibility and lineage evidence privately. Freeze
both selections before any acquisition; if either missing language cannot
be prospectively admitted, stop with no GPU work.

Prepare private fallback.json as a JSON list, exactly one object per missing
required language, no entries for already admitted languages. Example
(one object shown; if both missing include two objects with actual distinct
hashes and language ja/zh):

```json
[{"schema":"nemovox-78-input-preparation/v2","inventory_sha256":"64 hex","language":"zh","lineage":"original_recording","media":"/actual/local/original","media_sha256":"64 hex","parent_media_sha256":"same full hash","audio_stream":0,"lineage_evidence_sha256":"64 hex","recovery_exhausted":true,"recovery_evidence_sha256":"64 hex","selection_evidence_sha256":"64 hex","retained_parent_sha256s":["actual known full hashes"]}]
```

For ZH the recovery evidence commits the exhausted retained-specialist
admission evidence, not a missing-file search. The nominated ZH parent
may be in the retained-parent inventory but never in exposed parents.
No other retained fallback parent permitted. Unknown lineage -> BLOCKED.
Use full SHA256s and real path/stream values. Do not mutate historical
artifacts or use Riva checkpoint data for fresh preparation.

Authenticate current effective registry, lifecycle config and lock from
the accepted running consumer; bind NEMOVOX_LIFECYCLE_CONFIG and
NEMOVOX_LIFECYCLE_LOCK to the same admitted values (or same unset/default
state), not a new scratch lease. Do not source or publish raw environment.
Recheck quiescence and capacity before actual preparation. Use the
following one-use helper, including in the recovered-only case. It
preflights all missing required originals before acquisition and prepares
only missing languages, in ZH then JA order. It creates its own fresh leaf;
do not precreate it.
If fallback is needed, set the explicit flag and actual file digest.
If not needed, use no fallback options or live flag.

```bash
INV_SHA=$(sha256sum "$RUN/inventory.json" | cut -d' ' -f1)
REG_SHA=$(sha256sum "$REGISTRY" | cut -d' ' -f1)
PREP_ARGS=()
if test -f "$RUN/fallback.json"; then
  FALLBACK_SHA=$(sha256sum "$RUN/fallback.json" | cut -d' ' -f1)
  PREP_ARGS=(--fallback "$RUN/fallback.json" --fallback-sha256 "$FALLBACK_SHA" --confirm-live)
fi
"$PY" -m scripts.prepare_practical_input --root "$RUN/candidate" --commit "$TARGET" --inventory "$RUN/inventory.json" --inventory-sha256 "$INV_SHA" --registry "$REGISTRY" --registry-sha256 "$REG_SHA" --output "$RUN/input-preparation" "${PREP_ARGS[@]}"
```

Capture actual producer rc, elapsed and stdout/stderr privately. Before
dispatch verify the fallback list includes only the authorized originals, at most one per required language. Preserve
the original intent and terminal/failed receipts. If any stage fails
after reservation, do not rerun, create another prep root, regenerate,
switch specimen or continue scoring. The helper directly uses canonical
MOSS, source preservation, uncertainty binding and specialist MT with
connected hypotheses enabled, then deterministic disabled review projection.
No Qwen model acquisition, source recovery inference or rendering during
input preparation. Each language has its own durable intent and receipts
under input-preparation/zh or input-preparation/ja. Limit 3600 s per
recording, 7200 s aggregate observed preparation; preserve overshoot. For MOSS actual worker PID/lease and before/during/after
GPU observations establish exit/restoration; record these explicitly (MOSS
does not emit the native owned-Qwen stage receipt). Specialist actual batch
receipts attest owned release; include their allowlisted lifecycle metrics
and actual manifest/identity digests. No production job or export creation.
Observe complete producer exit and same idle lease/port before scored arms.

Only the helper-emitted input-preparation/inventory.json is eligible for
freeze and scoring. Verify final inventory and evidence, preserve private
originals, and stop if mandatory JA or ZH is not admitted. No extra FR
preparation. The review-stage cost ceilings and acceptance rules remain
unchanged; prep cost/elapsed must be separately reported and included in
overall task expenditure, not assigned to one arm or omitted.

```bash
FINAL_INV="$RUN/input-preparation/inventory.json"
INV_SHA=$(sha256sum "$FINAL_INV" | cut -d' ' -f1)
"$PY" -m scripts.qualify_practical_review prepare --root "$RUN/candidate" --commit "$TARGET" --inventory "$FINAL_INV" --inventory-sha256 "$INV_SHA" --registry "$REGISTRY" --registry-sha256 "$REG_SHA" --plan "$RUN/plan.json"
PLAN_SHA=$(sha256sum "$RUN/plan.json" | cut -d' ' -f1)
"$PY" -m scripts.qualify_practical_review run --root "$RUN/candidate" --commit "$TARGET" --inventory "$FINAL_INV" --plan "$RUN/plan.json" --plan-sha256 "$PLAN_SHA" --registry "$REGISTRY" --output "$RUN/results" --confirm-live
```

The prepare command records runtime-observation.json alongside plan.json:
two actual valid read-only Qwen4 observations, path-free component commitments,
changed fields and the selected current identity. A historical digest change
is allowed. Report differences and whether source, binding, file digest,
resolved path or cwd changed; do not infer a past cause from absent evidence.
The frozen latest identity must match each actual deferred client before
model acquisition. If different, preserve runtime-admission.json and stop
before that arm; no re-freeze after scoring starts. Current registry digest
must remain unchanged through the campaign. No model/runtime updates by agent.

Capture the actual producer exit even on failure. Do not rerun a possibly dispatched call or overwrite a frozen root. Observe exact native model start, terminal and release, active service and job status before/after. No new production jobs or exports. Verify no changed configuration or checkout, no changed preexisting job records, uploads or export destinations attributable to this scratch-only campaign; if material risk observed retain paired actual inventory and discrepancy, no intervention. Do not repeat #76 activation or full historical export campaign. Check main/head after execution.

## Evidence and handback

A engineering: existing exact-head Actions receipt; candidate source/tree and import/CLI binding. B natural: actual exposure-search and lineage evidence summaries (parent hashes, manifest hashes, counts, known omissions); freeze screened plan with selected IDs, input hashes, order and limits, plan/inventory digest. Do not export the private path-bearing originals. Required B-preparation evidence: screened original recovery/exclusion and selection inventory, preparation-source.json, preparation-plan.json, input-preparation.json, per-language preparation-intent.json, asr-evidence.json, mt-intent.json, mt-evidence.json, preparation-failure.json, runtime-observation.json and per-arm runtime-admission.json, actual producer rc/times, actual MOSS worker lifecycle/GPU and specialist batch receipts. Before sealing, reconcile full hashes to actual retained originals, actual native generation/token fields, complete source/MT owner cardinalities and final selected plan; report no preparation as zero observed calls, not invented empty receipts. If partial, retain every available original stage commitment and explicit missingness. Separate blind.json and unblind.json from runner; blind contains actual bounded private text for independent Central assessment; do not independently self-grade. C cost/operation: summary.json, all arm evidence.json/native-cost.json/lifecycle.json, actual intent/terminal/failure receipt projections, exit/elapsed, source/owner/coverage counts, actual final replay validation, physical SRT/ASS output digests and metadata, failed or missing required stages. Keep raw native payloads, selected full contracts, checkpoints, provider diagnostics and media on host; no whole raw logs, token IDs, absolute private paths or credentials. If partial, include every available completed or failed arm and omissions, not just summary. D scope: pre/post actual live consumer/resource state, job and config invariants, source/ref freshness; no activation. Evidence is not semantic PASS.

Create one private screened attachment archive in fresh $RUN/export (mode 0700), not GitHub. Copy only allowlisted runner projections and your screened host/plan/friction receipts; inspect all members, no raw media, paths, native content or credentials. Include manifest.json with relative path, byte count, SHA-256, producer commit/tree, required criterion coverage and missing reasons; do not hash manifest itself. Freeze blinded assessment input and unblind mapping separately; no label generation before Central. Create archive outside export root, verify archive member set/digests, return actual archive filename, bytes and SHA256 plus complete concise disposition. Preserve private source artifacts and all failed attempts. If blocked before generation, return screened admission and evidence of blocker; do not manufacture substitutes or repeat prior campaigns. No GitHub writes.

```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```

For each actual friction event retain scenario, requested_shape, effective_shape, rewrite_provenance, event_kind, execution_effect, correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate. Use canonical GHDEV-10 values (none, rtk_opencode_hook, shell_or_alias, other_harness_hook, unknown; pre_execution_rejection, execution_failure, successful_recovery, guard_annotation, harness_rewrite, runtime_misbinding, interface_discovery, other; not_executed, executed_failed, executed_succeeded, recovered_after_retry, unknown; yes/no/uncertain where appropriate). Preserve original observations; routine shell/path mistakes may be corrected within the same campaign before dispatch; stop on material authority or invariant breach. No request for repeated inference or deployment.

Final handback: A/B/C/D observed status and limitations, exact source and input identities, run/arm denominators, measured cost and release, zero-call replay, no opportunity or unresolved cases explicitly, private evidence archive path and digest, friction ledger. Stop for Central independent assessment and exact-head review. Do not claim promotion, acceptance, merge or closure.
