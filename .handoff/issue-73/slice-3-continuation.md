# Issue #73 — Slice 3 continuation: corrected static gate and outstanding execution

## Authority and scope
This is the continuation of Slice 3, not a new experimental campaign. Read AGENTS.md,
docs/ISSUE_73_STAGED_NARRATIVE.md (blob be89e0727ef6f763c4f9eac64282633f603682e7),
and the original .handoff/issue-73/slice-3.md (blob
f63430d525f1a0c7828e4d6cdf533c202d27cfbc) in full. This continuation
supersedes R1-R3 and publication locations; R4/R5 and protocol constraints
remain in force. Central authenticated the blocked evidence commit
aaa3f056a3e06d0de47374ab87d76377d7ec9bc5 (tree
28ac02d422611b5243f770e6f5c310cda8a31bff, sole parent
f9faa165240b95386f61f61eec47efe48dbcd5e2, tree
f4c7720592d1a8d278a02df385a0ec531194b442).
The sole failure is one ASCII space on blank line 89 of
scripts/staged_narrative_review.py, outside the preceding string. Central
removed that byte only. All 20 focused, 893 non-GPU and 88 separate Studio
tests passed at the original source. No live requests were made.
E2 recovered both prior strata; E3 froze rec_04/rec_11; retain both.
Neither prior results nor the failed gate is overwritten.

Antigravity CLI build-equivalent from /workspace/nvidia-transcribe.
Authority is bounded host validation, evidence acquisition and publication.
No semantic changes, source redesign, test weakening, prompt/schema/
configuration/dependency or protocol changes. Routine shell/path binding and
mechanical recovery of retained evidence allowed. A narrowly authorized
mechanical lane for a newly observed whitespace gate is described below;
otherwise preserve source immutable. No additional ASR, MT, audio/video,
corpus discovery, destination reference access, protected holdout access,
downloads, service eviction, PR, merge, deployment, activation or closure.

## C1 — Exact-head admission and fresh deterministic gate
Set HEAD_SHA, EXPECTED_TREE and INSTRUCTION_BLOB from exact kickoff.
Use Bash with quoted paths and owner-only scratch; preserve prior scratch
and all raw receipts. Check each actual producer exit before proceeding.

    umask 077
    OWNER=/workspace/nvidia-transcribe
    MAIN=a82103d8b38616b556eb6049073f96ccbf55c69c
    PRIOR=aaa3f056a3e06d0de47374ab87d76377d7ec9bc5
    TESTED=f9faa165240b95386f61f61eec47efe48dbcd5e2
    PREV=/workspace/nemovox-73-s3.TFNPFYON
    RUN=$(mktemp -d /workspace/nemovox-73-s3-cont.XXXXXXXX)
    CAND="$RUN/candidate"
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    RES="$OWNER/configs/model-resources.local.json"
    mkdir "$RUN/evidence-private"
    git -C "$OWNER" fetch origin refs/heads/issue/73:refs/remotes/origin/issue/73 refs/heads/main:refs/remotes/origin/main
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/issue/73)" = "$HEAD_SHA"
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/main)" = "$MAIN"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA^{tree}")" = "$EXPECTED_TREE"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:.handoff/issue-73/slice-3-continuation.md")" = "$INSTRUCTION_BLOB"
    git -C "$OWNER" diff --name-status "$PRIOR" "$HEAD_SHA"
    git -C "$OWNER" worktree add --detach "$CAND" "$HEAD_SHA"
    cd "$CAND"
    export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
    git status --porcelain
    git diff --check "$MAIN" HEAD

Require the only delta from PRIOR to be M scripts/staged_narrative_review.py
and A .handoff/issue-73/slice-3-continuation.md; the only source byte delta
from TESTED is the deletion of the ASCII space at line 89. Prove exact bytes
and Python AST equivalence using:

    "$PY" - "$TESTED" <<'PYCODE'
    import ast,subprocess,sys
    from pathlib import Path
    p="scripts/staged_narrative_review.py"
    old=subprocess.check_output(["git","show",sys.argv[1]+":"+p])
    lines=old.splitlines(keepends=True)
    assert lines[88]==b" \n"
    lines[88]=b"\n"
    new=Path(p).read_bytes()
    assert new==b"".join(lines)
    assert ast.dump(ast.parse(old))==ast.dump(ast.parse(new))
    print("EXACT_SINGLE_BYTE_AND_AST_EQUIVALENCE=PASS")
    PYCODE

Heredoc executed without leading indentation. Verify current imports in
both interpreters with the actual candidate cwd:
    "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.staged_narrative_review as s, scripts.qualify_staged_narrative as q, scripts.staged_narrative_evidence as e; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert all(Path(m.__file__).resolve().is_relative_to(root/"scripts") for m in (s,q,e))'
    "$STUDIO_PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.staged_narrative_review as s, scripts.qualify_staged_narrative as q, scripts.staged_narrative_evidence as e; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert all(Path(m.__file__).resolve().is_relative_to(root/"scripts") for m in (s,q,e))'
    "$PY" -m compileall -q src scripts tests
    "$PY" -m pytest -q tests/test_staged_narrative_review.py
    "$PY" -m pytest -m "not gpu" -ra
    "$STUDIO_PY" -m pytest -m "not gpu" -ra tests/*studio*
    git status --porcelain

Capture actual exits and log commitments; no pipes masking failure.
Retain prior frontend/5 disabled parity by exact dependency exclusion,
no repeat. Exact-head local fallback only; no trusted Actions claim.

Mechanical lane: if an unexpected git diff --check failure identifies
another trailing ASCII space/tab on a wholly blank line OUTSIDE every
Python string/comment/token in the three new Slice 3 scripts only,
the agent may remove only the implicated whitespace, prove complete byte
diff and AST equivalence, review the entire change and prove no other
modified paths. This is not permission for general formatting, changing
indentation, prompts, test semantics or evidence. If unable to prove
mechanical equivalence, or any non-whitespace diagnostic occurs, STOP
affected live work and return Central. Before any live work after such a
repair, commit exact narrow delta as a single ordinary child of the
authenticated kickoff head, require remote still at parent, nonforce
push once, verify actual ref/tree/parent/diff and fresh all C1 checks on
that exact new HEAD; bind HEAD_SHA and evidence to this effective head.
No source mutation otherwise. No changes to test or instruction bytes.
Retain prior receipts and report mechanical delta separately. This
exception prevents a second needless handback for trivial static defects;
it does not authorize semantic remediation or waiving a failed gate.

## C2 — Preserve and authenticate frozen inputs (no prepare/recovery rerun)
Original private archive at PREV/nemovox-73-slice3-private-evidence.tar.gz:
13646 bytes; SHA256
fdc0e415b16977a3a2847ddc785b946b02f987fafeefd0d8021a85b4e2105eed;
manifest SHA256
3cae47303f007f5f749a497f91f101d45fcad3b60ae7950148b3c4b963ac13fd.
Prior admission-projection.json 6364 bytes SHA256
3d2eeb77f60ad1282b5132339039a726dab952310f98b5a0d95b5081e0da1bcd.
Prior prior-arc-recovery.json 33017 bytes SHA256
5d8256fe20a01a75a4af8af743bc63830f2058b27f0c5b589a22663eae968ec2.
Verify archive and member hashes and actual prior frozen admission
manifest/locators retained host-only, without opening destination text.
Use PREV/admission/rec_04.plan.json and PREV/admission/rec_11.plan.json,
corresponding .provenance.json and exact prior CONTRACT/CKPT locators.
If actual retained admission leaves differ, bounded recovery within PREV
and the exact previously admitted producer roots only by names and
hashes; do not repeat inventory or discover additional candidates.
Do not regenerate plans or provenance or call prepare/recover again.
No model call or reference acquisition in C1/C2.

Frozen commitments (raw SHA256 unless labelled canonical):

rec_04:
  contract bytes=2721412
  CSHA=9d5bf0a5c1893dd870967ff26d86de234e839ed67938efb7a045ff3787719900
  retained checkpoint bytes=6596144
  KSHA=599031953d6268f38837e0b7ac14f01eecd2680b35d2da741ed47ea67f98ee2f
  PSHA=f6ba012da59b491fe3ad79ffb4f3839b7d67a6321ef9240bea08a4b3f6e6f838
  PLAN_RAW=a2881c1b2911476205687d338e44632a53403fcc9c44a6aedc62f460255f5a45
  PLAN_SHA=10f1bfbd18a57819df8e40cd184c8a0b2946145a7c0c715d696a6e7a6a98f3b9
  source_rows_sha256=d9745300b6d7cc9130c76c5e84a4ff3fbc5e702394466aec7a64a033b5c18385
  308 occurrences, 308 owners, 12 window owners, all 308 source/primary and geometry matched

rec_11:
  contract bytes=4487189
  CSHA=6c4e660a4dc148174cab0be70516115705e9455d8d52c2431e1728a06573bcee
  retained checkpoint bytes=7376523
  KSHA=28df72051a6af7ab0bde0e09f104478de2ec03f74e7d7675ac49a04b3f9188d0
  PSHA=245338fbe79c25f9079d8505f2908fb871ca4471ff901ba11371d8c4a9ab6898
  PLAN_RAW=da97346d603f1b23189872196ec1678d45b63675907ef7458535a9cc0d173890
  PLAN_SHA=d73124eef536bad1fd42e1b5d5c3c7e83443e7d38bc3446dab49ff14c05936f4
  source_rows_sha256=78751bb800e5dbbefb28c520fc7d02b283e6eb81cc7b684aba06bcac3449f5ad
  425 occurrences, 302 owners, 12 window owners, all 425 source/primary and geometry matched

Before any live work verify both frozen selected records and actual bytes
against these commitments; use sha256sum, stat -c %s, and canonical
digest verification. To verify exact current prepare semantics without
writing new artifacts or invoking a client, run once per recording from
CAND with actual frozen variables:

    "$PY" - "$ALIAS" "$CONTRACT" "$CSHA" "$CKPT" "$KSHA" "$PROV" "$PSHA" "$PLAN" "$PLAN_RAW" "$PLAN_SHA" <<'PYCODE'
    import sys
    from scripts import qualify_staged_narrative as q, reference_qc as qc
    from nvidia_transcribe.recording_context import digest
    alias,cp,cs,kp,ks,pp,ps,planp,pr,pc=sys.argv[1:]
    for p,h in ((cp,cs),(kp,ks),(pp,ps),(planp,pr)):
        assert qc.sha_file(p)==h
    frozen=qc.read(planp)
    assert digest(frozen)==pc
    assert frozen==q.plan(qc.read(cp),alias,cs,ps,qc.read(kp),ks)
    print("FROZEN_INPUT_EQUIVALENCE=PASS",alias,pc)
    PYCODE

No inference or writes in this verification; q.plan is the actual pure
offline plan function used by the run command. No re-selection. Record
R2=REUSED_PASS and R3=REUSED_PASS only upon identity and equivalence
verification. If one original missing or changed, record affected alias
BLOCKED, no substitution; proceed independently with the other only if
all remaining gates pass. If original archive unavailable, recover
authenticated member commitments from actual prior evidence, not guessed
bytes; explicitly classify any missing required evidence.

## C3 — Execute only outstanding R4/R5
After C1 PASS and C2 admission, follow original R4/R5, using fresh RUN
and actual HEAD_SHA (including any admitted mechanical child). Refresh
read-only model fingerprint, config SHA, pending journal/ownership, assets,
GPU availability and actual lifecycle; fingerprint must remain
0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598,
config SHA256 edf5889ded5090015e9d7024b8a77179a707f5e204e47786d2718936dc75ef8d.
Actual 0 physical requests in blocked prior phase; unchanged total cap96
(4 controls, <=46 each for two frozen recordings). No new acquisition
before fresh admission. Read-only runtime precheck per original R4.
Use fresh absent output leaves. Execute once:

    "$PY" -m scripts.qualify_staged_narrative controls --source-root "$CAND" --expected-commit "$HEAD_SHA" --model-resources "$RES" --output-dir "$RUN/controls" --confirm-live

For admitted rec_04 then rec_11 restore exact frozen ALIAS, CONTRACT,
CSHA, CKPT, KSHA, PROV, PSHA, PLAN, PLAN_SHA and set OUT="$RUN/$ALIAS":

    "$PY" -m scripts.qualify_staged_narrative run --source-root "$CAND" --expected-commit "$HEAD_SHA" --alias "$ALIAS" --contract "$CONTRACT" --contract-sha256 "$CSHA" --provenance "$PROV" --provenance-sha256 "$PSHA" --retained-checkpoint "$CKPT" --retained-checkpoint-sha256 "$KSHA" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --model-resources "$RES" --output-dir "$OUT" --confirm-live

For complete recordings, offline exact replay (no additional model):
    "$PY" -m scripts.staged_narrative_evidence project-run --source-root "$CAND" --expected-commit "$HEAD_SHA" --run-root "$OUT" --contract "$CONTRACT" --contract-sha256 "$CSHA" --plan-sha256 "$PLAN_SHA" --output "$RUN/$ALIAS-replay"

Original R4/R5 terminal, resource, privacy, cost, assessment, failure
and independent-continuation rules apply. A known valid negative output
is not a reason to resample; incomplete known terminal model limitation
preserved; unresolved transport, ownership or resource failure stops
affected live execution. Do not rerun for missing export or evidence
projection; recover retained original preimages without inference.
If semantic replay defect arises, preserve original raw evidence and
return Central, no source patch. Retain all candidate pools, selected
tracks, catalog, native logs, request/schema/response, exact seal and
blinded assessment packages host-only. Screened per-owner arc/candidate/
rank/veto and receipt projections required, not merely aggregate claims.
No independent labels are presently admitted; follow original R5
assessment command only if actual eligible independent labels already
supplied for these exact questions, otherwise BLOCKED. Do not seek
assessors, open destination references or repeat prior reference admission.

## C4 — Consolidated continuation evidence
Original E1-E8 matrix remains, with E2/E3 scoped reuse and newly
executed E1/E4/E5/E6/E7/E8. Include source equivalence receipt, actual
full deterministic verification, original frozen input verification and
current live/replay outcomes, no self-grading. Required prior evidence
commit/archive hashes and artifact references, not duplicate prior archive
contents. Preserve previous scratch/archives unchanged. Use E1-E8
requirements of original R6 with new publication root only:
.handoff/issue-73/evidence/slice-3-continuation/
Five public files summary.json, checks.json, preservation.json,
friction.yaml, manifest.json. New screened private archive
nemovox-73-slice3-continuation-private-evidence.tar.gz under RUN
(0700 directory, 0600 archive). Explicit manifest allowlist, exact
hash/bytes/regular relative members, no private dialogue, private media
paths, raw prompts/reasons/thought, credentials or source text. No
unnecessary retransfers. E1 current test/identity/exit/log commitments,
E2 prior arc recovery reused with exact commitment, E3 frozen plans and
equivalence, E4 controls, E5 full/partial A-D and replay detailed
screened projections including actual receipt and per-owner data, E6
assessment readiness/commitments and absence of independent labels,
E7 preservation and fresh lifecycle, E8 integrity and friction.
Required detailed screened native receipt projections and safe decisive
failure excerpts; preserve originals host-only. Missing evidence typed,
not PASS. Original R6 exact delivery fields remain required; include
original and effective source/trees, prior failure/evidence identities.
One evidence-only nonforce commit with actual effective HEAD_SHA parent
after verifying exact remote and full staged diff, fetch/readback exact
commit/tree/parent and manifest. If mechanical exception used, report
separate corrective commit and exact new executed source. No overwriting
prior evidence, no PR, no merge/activation/deployment/closure.
Terminal SLICE3_CONTINUATION=COMPLETE_FOR_CENTRAL_ADJUDICATION|PARTIAL|
FAIL|BLOCKED|STALE. Operator attaches new private archive. Stop.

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
