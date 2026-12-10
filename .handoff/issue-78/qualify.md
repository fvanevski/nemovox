# Issue 78 single bounded natural qualification

Use docs/ISSUE_78_PRACTICAL_QUALIFICATION.md as the frozen protocol. Do not edit production, create another PR, run another research campaign, regenerate upstream ASR/MT or deploy. Central owns code, evidence adjudication and PR review. The kickoff pins exact candidate commit/tree and this file. Current accepted main is 1bc9628dd40206ab68d3373ee86da080c0530d6a. Use the existing owner checkout /workspace/nvidia-transcribe and its .venv/bin/python; no installs, model downloads or changes to services. Ordinary reversible scratch/worktree setup and read-only host inspection authorized. Resolve live harness before launch. If runtime coexistence requires exit, do not bypass resource ownership.

## Admission and preparation

Use a private fresh root; commands below Bash, run in a child shell or equivalent agent shell. Set TARGET to the exact kickoff value (do not discover a moving target). Fetch before object proof, verify remote and actual clean detached tree. Verify accepted main ref still matches, no overlapping production job/writer or inference owner, cooperative lock/selected journal and port 8001 available, actual GPU capacity. Studio may remain running idle. No evictions or unrelated service changes. Authenticate exact effective migrated model registry from the accepted running consumer, pass that path explicitly; registry digest and Qwen identity checked by runner. If host config drift or required admission fails, stop before inference, preserve evidence; no automatic repair of production. Verify exact-head trusted Actions success before model execution. No repeat of full CI locally.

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

Inspect actual retained accepted natural jobs and prior frozen cohort manifests/ledgers (including all #73 natural rec_04/rec_11 and earlier natural development inputs, not merely aliases). No library-wide media scan. Construct private $RUN/inventory.json before any inference. Use exact parent hashes and actual receipt/lineage digest evidence, not filenames/guessed independence. Schema:

```json
{"schema":"nemovox-78-practical-qualification/v1","scope":"actual bounded exposure inventory sources and coverage","exposure_inventory_complete":true,"exposed":[{"parent_media_sha256":"64 hex","evidence_sha256":"64 hex"}],"inputs":[{"language":"ja","contract":"/actual/retained/translated.contract.json","contract_sha256":"64 hex","checkpoint":"/actual/retained/specialist-MT-checkpoint.json","checkpoint_sha256":"64 hex","media":"/actual/original/media","media_sha256":"64 hex","parent_media_sha256":"same original media hash","lineage":"original_recording","lineage_evidence_sha256":"64 hex"}]}
```

The example placeholders are not evidence. Inventory all admissible originals in the bounded retained-job scope, including ZH and FR if available. Use actual MT checkpoint, not translation-review checkpoint. Unknown lineage/exposure -> omit with reason, set completeness false if required exposure inventory unavailable. Preserve evidence files privately and return screened identity/coverage summary including excluded cases and actual evidence commitments, no paths or raw media. No source/MT regeneration. Freeze scope and source identities prior to prepare.

```bash
INV_SHA=$(sha256sum "$RUN/inventory.json" | cut -d' ' -f1)
"$PY" -m scripts.qualify_practical_review prepare --root "$RUN/candidate" --commit "$TARGET" --inventory "$RUN/inventory.json" --inventory-sha256 "$INV_SHA" --plan "$RUN/plan.json"
PLAN_SHA=$(sha256sum "$RUN/plan.json" | cut -d' ' -f1)
# Set REGISTRY to authenticated actual effective accepted private registry path.
"$PY" -m scripts.qualify_practical_review run --root "$RUN/candidate" --commit "$TARGET" --inventory "$RUN/inventory.json" --plan "$RUN/plan.json" --plan-sha256 "$PLAN_SHA" --registry "$REGISTRY" --output "$RUN/results" --confirm-live
```

Capture the actual producer exit even on failure. Do not rerun a possibly dispatched call or overwrite a frozen root. Observe exact native model start, terminal and release, active service and job status before/after. No new production jobs or exports. Verify no changed configuration or checkout, no changed preexisting job records, uploads or export destinations attributable to this scratch-only campaign; if material risk observed retain paired actual inventory and discrepancy, no intervention. Do not repeat #76 activation or full historical export campaign. Check main/head after execution.

## Evidence and handback

A engineering: existing exact-head Actions receipt; candidate source/tree and import/CLI binding. B natural: actual exposure-search and lineage evidence summaries (parent hashes, manifest hashes, counts, known omissions); freeze screened plan with selected IDs, input hashes, order and limits, plan/inventory digest. Do not export the private path-bearing originals. Separate blind.json and unblind.json from runner; blind contains actual bounded private text for independent Central assessment; do not independently self-grade. C cost/operation: summary.json, all arm evidence.json/native-cost.json/lifecycle.json, actual intent/terminal/failure receipt projections, exit/elapsed, source/owner/coverage counts, actual final replay validation, physical SRT/ASS output digests and metadata, failed or missing required stages. Keep raw native payloads, selected full contracts, checkpoints, provider diagnostics and media on host; no whole raw logs, token IDs, absolute private paths or credentials. If partial, include every available completed or failed arm and omissions, not just summary. D scope: pre/post actual live consumer/resource state, job and config invariants, source/ref freshness; no activation. Evidence is not semantic PASS.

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
