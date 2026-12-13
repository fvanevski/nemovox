# Issue #91 A1 — zero-inference reconstruction

Governing issue #91, parent #90, accepted #88 main a63b64fb97020a869511f3f3d077126c1bcd298e tree 88b32b8f143371d5a66ea296a66b62dc3b157df5. This branch carries a Central-authored diagnostic prototype, not changed application behavior. Do not activate, patch or rerun the historical job. A2/A3 require Central adjudication of this evidence; no inference in A1. Read AGENTS.md in full.

LOCAL_AGENT_HARNESS=codex (Antigravity interchangeable)
LOCAL_AGENT_PRIMARY=build (caller-owned worktree setup and evidence publication, not semantic redesign)
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
SOURCE_REMOTE_UPDATE=allowed only for deterministic syntax/format/import-path repair of the two new handoff files; no changes to algorithm, expected results, production, tests or gates
EVIDENCE_REMOTE_UPDATE=allowed for screened summary/receipt only
REMOTE_UPDATE=allowed within these surfaces
EVIDENCE_ROOT=.handoff/issue-91/evidence/a1
EVIDENCE_PACKET_REQUIRED=yes
INDEPENDENT_PR_REVIEW=central-owned
PUBLICATION_FRESH_REVIEW/VERIFY=only actual live harness required publication gates; no invented OpenCode V1 gate
Handing the kickoff to the agent authorizes every declared step. No repeat approval for routine in-scope setup, repairs, or publication. Actual native permission denials remain binding. No PR, merge, close, deployment, service manipulation, external writes, GPU calls, installs, source/MT regeneration, media scan or historical-job recovery. Stop affected line at semantic/authority/privacy conflict, continue independent safe observations. Branch movement = STALE, no reconciliation. No destructive cleanup. Preserve all original artifacts.

## T1 — Admit exact source and original inputs

From owner /workspace/nvidia-transcribe use Bash; no env file or model registry needed, no service config. Read native tool permissions first, use raw native commands or rtk proxy if required by actual harness, preserve command-shape events. Use actual kickoff TARGET and TREE (do not discover a moving target). Execute shell blocks in a child Bash; persist the actual RUN path and bind variables again when tools start a new shell.

    set -euo pipefail
    umask 077
    OWNER=/workspace/nvidia-transcribe
    TARGET=<kickoff commit>
    TREE=<kickoff tree>
    git -C "$OWNER" fetch origin main issue/91
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/issue/91)" = "$TARGET"
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/main)" = a63b64fb97020a869511f3f3d077126c1bcd298e
    test "$(git -C "$OWNER" cat-file -t "$TARGET")" = commit
    test "$(git -C "$OWNER" rev-parse "$TARGET^{tree}")" = "$TREE"
    RUN=$(mktemp -d /workspace/nemovox-91-a1.XXXXXXXX)
    git -C "$OWNER" worktree add --detach "$RUN/candidate" "$TARGET"
    test "$(git -C "$RUN/candidate" rev-parse HEAD)" = "$TARGET"
    test -z "$(git -C "$RUN/candidate" status --porcelain)"
    git -C "$RUN/candidate" diff --name-status a63b64fb97020a869511f3f3d077126c1bcd298e "$TARGET"
    PY="$OWNER/.venv/bin/python"
    test -x "$PY"
    cd "$RUN/candidate"
    export PYTHONPATH="$RUN/candidate/src:$RUN/candidate" PYTHONDONTWRITEBYTECODE=1

Only the A1 handoff files may differ from the accepted production tree (plus any previously authenticated A1 evidence-only descendant, if applicable). Verify instruction blob against kickoff via git rev-parse "$TARGET:.handoff/issue-91/slice-a1.md". Native read-only Git object proof and candidate module import binding are sufficient; no typed operational-schema gateway. Keep owner checkout unchanged.

Audit archive path supplied privately in kickoff; identity 409671 bytes SHA256 2fa10a3d394d73b0c10fd27b3c4a5902e440559759a06740b7582d73067f69d5, manifest 75ef57c9dd85f5d628e733de6a4a173259bc3c6e813ceac01506bf6a2fabe931; 22 regular members/21 payload commitments. Verify archive member inventory, actual manifest payload hashes and sizes, no duplicate/unsafe paths, no extraction of links. Read privately using structured parsing, not cat/raw tool output. The previously accepted selected contract commitment is cb60558c8d375892e26f5af0c88d13bec52dd0ada91506bc411548ec1dddcf71; accepted ASS 16400ad0784a30ef16a5cd064d59184291898f2aa74447869affa8a52c8cd3cc and SRT 99e4e0481294bc2fc09742ce92ceb955d07e20248c61f82032ca64bd700391e4. Resolve original job, actual translated contract and native review progress/v6 checkpoint from authenticated audit inventory/manifest and accepted #88 receipt. Exact checkpoint path/hash not available to Central; this is bounded host-only evidence admission, not permission to choose a different specimen. Bind selected contract/checkpoint actual bytes to original audit inventory or original receipt; if selected commitment is semantic rather than byte hash, prove original digest algorithm and actual file hash separately. Do not infer identity from matching filenames/counts. Record the 92 internal/11 exported artifact inventory original commitments and recheck originals at exit; no new full media hash campaign if original immutable identity already established. Missing original bytes or binding = BLOCKED. Never modify those paths. Capture exact input paths only in private admission receipt; public-safe digest/count/status only. Done: verified source and archive/manifest/payload identities, actual frozen checkpoint/contract paths and digests, original preservation snapshot.

## T2 — Execute producing-source canonical replay and fixed counterfactuals

Use existing owner .venv, candidate cwd, PYTHONPATH as above. First run:

    "$PY" .handoff/issue-91/replay-a1.py --self-test

Bind AUDIT, CONTRACT, CHECKPOINT to the authenticated T1 paths, C_SHA and P_SHA to the corresponding actual byte SHA256s established by the original evidence (not hashes of arbitrary substituted files). Execute once, capture exit and elapsed privately, no output of full payloads:

    "$PY" .handoff/issue-91/replay-a1.py --audit "$AUDIT" --contract "$CONTRACT" --checkpoint "$CHECKPOINT" --contract-sha256 "$C_SHA" --checkpoint-sha256 "$P_SHA" --output "$RUN/replay" >"$RUN/replay.stdout" 2>"$RUN/replay.stderr"

Output leaf must be absent. No precreation. If a routine path/permission/import issue occurs before replay or a deterministic read-only failure leaves no successful output, preserve original logs, fix only mechanical issue, use fresh leaf if needed; do not overwrite results. No live network/model calls. No repeated semantic experiment. The canonical production replay validates exact response/schema/owner/order, source/MT/timing/speaker and actual final allocation/guard/smoothing bindings. Expect exactly 277 final comparator owners including 74 atomic. Replay uses unchanged application code; local new prototype is only policy-only counterfactual. Inspect actual stdout allowlisted scalars; private error messages may contain text, screen before display. If canonical replay fails, return exact typed boundary and screened diagnostics, do not bypass validation.

Contract: same statuses neutral, non-supported to supported positive, supported to uncertain/deficient and uncertain to deficient regressions, deficient to uncertain distinct unresolved contrast. A consequential defect-relief annotation must explicitly identify removal of the original material error and preservation of supported core meaning without new unsupported specificity or consequential loss; must be bound to same criterion and actual source/candidates. Never infer this annotation from historical categorical status or free-form reason. Strict prototype leaves such contrasts unresolved (not mislabeled regression) and blocks automatic selection until sufficiently established. Neutral and optimistic variants are sensitivity bounds, not shipping policy; compare actual frozen categorical inputs, preserve original decisions. A positive decision remains subject to actual material vetoes and existing post-selection/atomic guards. No inferable fallback from missing/malformed assessment. Explicit minor contrast diagnostic; omitted materiality consequential. No new candidate/source rewrite. Preserve unresolved primary fallback separately from adequate selection. Never execute new selector on a live job or claim counterfactual delivered selection. Preferred-path original receipts remain separate. The existing canonical keyed decoder remains the malformed/duplicate/foreign owner and schema authority. Self-test covers nine transitions, mixed contrasts, veto, minor/omitted materiality, duplicate/invalid criteria. Canonical replay is the original decoder/atomic/guard control; new shared receipt/schema/guard implementation remains Central after data-dependent contract adjudication. Done: canonical exact replay and all prototype self-tests, complete owner ledger and aggregate transition/sensitivity counts. Preserve failed or partial results.

## T3 — Match prior audit evidence without new semantic judgment

Use actual authenticated audit case/grade map, not time-only join or invented label. For each graded owner or audit group bind exact constituent IDs, observed source/primary/proposal/final selected allocation, case ID and independent/reference-relative grade from retained audit. Record ambiguity/unmatched joins, audit denominator 51 chronological gradable + other targeted cohort (63/264 across cohorts), not population estimates. Separate owner from group and utterance denominators. NV-MAN-000/-096 (reducer), -058 (actor direction), -223 (adjacent continuity), -243 (neither candidate); verify actual category vs reason vs selected and guard result, actual contextual/evidence exposure, source uncertainty/unresolved audio. Capture prior independent grades verbatim in private packet, no local regrading, no reference in generation. For all changed sensitivity owners return compact private per-owner original/final category/choice/guard/matched grade, flags and exact allocation (no media), unresolved/ungraded explicit; include actual bounded relevant source/adjacent/evidence projections for named cases and changed owners with available grades, no full duplicated recording/catalog/native payload. For all other owners retain full ledger locally and return compact rows of owner commitment, atomic flag, transition counts, actual final statuses, sensitivity outcomes, exposure commitments; avoid copying raw text into public evidence. Distinguish actual evidence available vs missing and model category vs rationale. Preserve known failed audit/qualification results; no claim that changed choice repairs meaning merely from sensitivity.

#78 practical route currently uses staged/preferred, bilingual specialist, catalog off. Its existing plan selects complete source when within budget, otherwise local with one bounded expansion only for clean explicit abstention; never lift veto or treat availability as utility. #73 narrative/continuity is separate advisory/eligible fallback only. Central has inspected canonical comparator, preferred admission, replay, practical context and affected resume/selection/guard surfaces. Return actual retained settings and exposure/receipt counts, no new architecture decision or production changes. Central will own shared admission and A2 independent protocol (fixed candidate pools, actor/polarity/adjacent/ambiguity protected controls, no inference until frozen budget and independent cohort). If new evidence demonstrates a different failure, report it, do not redesign. Done: matched audit evidence with explicit omissions and earliest evidenced failure boundary, actual context/evidence availability, policy-only vs elicitation distinction.

## T4 — Preserve and return one packet

Before/after rehash original artifact map and exact contract/checkpoint/audit; verify clean isolated worktree, unchanged owner checkout/current app and main, no new historical job, no new inference (zero authorized, report actual observations). No need to inspect unrelated services or perform GPU checks for zero inference. Record actual source/runner identity and original/after hashes, terminal exits, timing and no writes to originals. Evidence matrix:
- A1-1 REQUIRED private admission.json: archive and 21 payload hash reconciliation, source/tree/blob, authenticated original job/contract/checkpoint receipts, before/after artifact maps; public hashes/counts only.
- A1-2 REQUIRED private owner-ledger.json and canonical replay (local raw; screened owner projection in archive), runner stdout/exit and summary.json: exact production replay, 277/74 cardinality, transition/counterfactual counts, all matched owner dispositions and guard statuses. Public summary only; no dialogue, paths, reasoning, raw receipts.
- A1-3 REQUIRED private matched-cases.json: audit case mapping and original grades, exact bounded named/changed graded allocations and actual relevant source/adjacent/evidence exposure, reason/category distinction and explicit missingness. Supporting actual previous audit references and context receipt commitments. No new assessments.
- A1-4 REQUIRED preservation.json, scope and friction: original/after commitments, zero-inference observation, actual native execution exits, source/branch/tree/cleanliness, complete delta and changes. Public screened summary and friction; private actual local paths. Supporting source/consumer notes; no independent PR review by agent.

Private attachment: create fresh mode-0700 export leaf under RUN and copy screened reviewable originals/projections only; archive outside leaf, manifest path/size/SHA256 per regular member excluding manifest itself, check member set and hashes, no secret/private host paths in archived content except specifically needed private input identity receipt, no full media/native responses/checkpoints or raw provider diagnostics. Include every required private projection or explicit reason and BLOCKED for missing required evidence. Retain raw local files, don't upload them. Return actual private archive path, bytes/SHA256, manifest digest; user attaches archive to Central. Public branch evidence: screened summary.json, preservation.json (path-free), friction.yaml and manifest.json under .handoff/issue-91/evidence/a1, no dialogue/reasoning/private paths/credentials/full checkpoint; include private archive digest and explicit required private attachment. Verify no production/build/runtime consumers of evidence path. No redundant private copy of already-public files unless needed for manifest.

If any mechanically necessary repair, consolidate one commit with exact parent TARGET; restrict to syntax/format/import-path correction of staged diagnostic, no behavioral/expected-value change. Prove complete diff, self-test/cheap static gates, actual required harness publication gate if any, fresh remote issue/91 equals TARGET before non-force push HEAD:refs/heads/issue/91, read back actual remote full SHA, rebind/re-execute affected offline checks from new head. Evidence-only commit separately at most one; stage exact named public paths only, verify complete diff, exact current parent and remote ref, push non-force, read back; no force, PR, merge, closure. Unexpected movement -> STALE; ambiguous write -> inspect actual remote ref before any continuation. If public publication denied, return EVIDENCE_PUBLICATION=BLOCKED and include screened evidence in private archive; no permission workaround. Record original execution head distinct from evidence carrier. Final handback in conversation: actual harness, source/tree/blob, input digest/manifest, per-criterion PASS/FAIL/BLOCKED, actual exit/elapsed, observed cohort and transitions, matched/unknown denominators, findings/residuals, deviation diffs/reasons, commits and remote readback, archive path/bytes/SHA256/manifest, exact evidence route. Stop for Central; no inference/promotion claim.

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

Empty form:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"

Preserve material recovery/annotation, distinguish substantive FAIL from friction; sanitize sensitive values, mark omitted_sensitive_values truthfully. Actual observed command/guard controls, no invented capabilities.
