# CSU Phase A engineering correction and preservation

Authority: operator-authorized final CSU qualification, #93/#90 and AGENTS.md. Original Phase A at 43f0ade1315fea30b1f887df71f29060ab4d5336 / c77c25f4d8082811e8b3ab1a1e52cd7145998bfc remains FAIL for T1/T2B. No native execution. Private archive 130103 B SHA256 a5d03507cbb1bfcc19fbc9aa8acb42a24c0292be38f74657689adf089199b2a8, manifest 72cc743620c18ddaaf2b5bab13c69ecdb9d68a0d9bf8acf23f20c74d801ab4fc, 147 regular members/146 payload commitments verified. Preserve it and original scratch /workspace/nemovox-93-csu.HQaQQwpi unchanged. Retrospective assessment and all 11 scratch renders accepted as exposed diagnostics; no new assessment, no C1 rerender, no new native request or old native replay.

Central authored two **pre-native engineering** corrections, not favorable-result tuning: connected target constituents must be same speaker (canonical invariant untouched); six intended positive families and paired counterparts now have text-fit MT, isolated preceding context interval, a subsequent coherent same-speaker cue sufficient to exercise canonical clamp rather than split/stack. Target source and preceding source/English context unchanged; all answer keys, rubric, cohort size, prospective screen, model controls, production code and ownership/timing gates unchanged. Source/MT/geometry of the revised synthetic controls are re-frozen before any model execution. Original preflight has zero authored-witness renders; do not retroactively treat it as pass. Added explicit cross-speaker rejection and canonical lane/single-event geometry tests, actual per-group preflight diagnostic receipts. No more fixture adjustments by local agent, no gate relaxation.

**Host admission remains blocked independently.** Previous inconsistent checkpoint digests at unchanged size plus actual Btrfs corruption_errs=9946193 on single-device filesystem, unavailable privileged SMART, limited kernel log visibility. Three stable chunk/file hashes and prior runtime match establish scoped read reproducibility only. Root cause UNVERIFIED; no inference. Preserve prior hashes and diagnostics. Do not reset counters, write to suspect storage merely to rerun a qualification, start scrub/repair, drop caches, perform stress tests, install or mutate services. Operator should verify existing backups or back up irreplaceable data to independent storage without overwriting known-good backups, and obtain privileged read-only device health, Btrfs counters and existing scrub status, complete accessible kernel error context, before further workload. Full data/metadata/device/memory/CPU diagnosis and any repair/stress require separate scope and authority. No automatic permission from diagnostic results. If current storage cannot be safely used, stop host writes and deliver available evidence; Central can retain the corrected candidate on GitHub.

## Bounded continuation (offline only)

Run after operator has established an appropriate writable scratch/worktree location and ordinary host integrity precautions; do not assume the old workspace mount is safe. No broad new campaign. Use existing owner and interpreter only when operator permits safe use of their filesystem; no installation. Launch same admitted Antigravity build or Codex. Follow current exact head/tree/blob kickoff. Fetch exact remote before materializing. Preserve old scratch and archive. New scratch root (operator-approved SAFE_ROOT; default /workspace only if confirmed safe for writes):

```bash
OWNER=/workspace/nvidia-transcribe
OLD=/workspace/nemovox-93-csu.HQaQQwpi
umask 077
RUN=$(mktemp -d "$SAFE_ROOT/nemovox-93-csu-repair.XXXXXXXX")
chmod 700 "$RUN"
git -C "$OWNER" fetch origin refs/heads/issue/93
test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$EXPECTED_HEAD"
test "$(git -C "$OWNER" rev-parse "$EXPECTED_HEAD^{tree}")" = "$EXPECTED_TREE"
git -C "$OWNER" worktree add --detach "$RUN/candidate" "$EXPECTED_HEAD"
cd "$RUN/candidate"
export PYTHONPATH="$RUN/candidate/src:$RUN/candidate"
PY="$OWNER/.venv/bin/python"
"$PY" -m compileall -q src scripts tests
"$PY" -m pytest -q tests/test_contextual_utility.py tests/test_qualify_contextual_utility.py tests/test_qualify_checkpoint_integrity.py tests/test_pressure_delivery.py tests/test_pressure_delivery_qualification.py tests/test_pressure_alternatives.py tests/test_pressure_applicability.py tests/test_recording_review.py tests/test_translation_review.py tests/test_semantic_processing.py tests/test_adaptive_presentation.py tests/test_qualify_practical_review.py tests/test_subtitles.py -m 'not gpu'
git diff --check 86d2630d5ef33d274d8dd1451e18e20add1bbe6a HEAD
```

Actual exits and new exact-head validation.json required. Any failed test: stop affected preparation; return sanitized first invariant, actual nodeids/exits; no source remediation. Reuse the original authenticated retrospective evidence as is, do not grade or render again. Copy accepted offline directories with privacy modes, no modifications to retained files; preserve all old archive commitments, validate hashes after copy.

```bash
test "$(sha256sum "$OLD/retrospective-render/result.json" | cut -d' ' -f1)" = a29912ec57043e5cf8b114dc44912a250cbaeda8cd6d8009514f1d21b74bf058
test "$(sha256sum "$OLD/retrospective-grades.json" | cut -d' ' -f1)" = 0b877323f5460047ea8da7af05647657ac13055824f17f5417a3ecb4072933a8
cp -a "$OLD/retrospective" "$OLD/retrospective-render" "$OLD/retrospective-grades.json" "$RUN/"
"$PY" -m scripts.qualify_contextual_utility prepare --root "$RUN/candidate" --commit "$EXPECTED_HEAD" --output "$RUN/prepared"
```

Run the revised prospective preparation once only after tests pass. Inspect all actual per-group preflight records and final plan: all 16 groups, two actual protected bypass controls, at least two positive physically gaining families under unchanged screen. No inferred witness success; return actual before/after emitted bytes, geometry, and any unavailable or excluded group. If failed or ready=false, preserve and return, no retry or altered fixtures.

Do not rerun the multi-pass checkpoint digest campaign merely because the fixture changed. Prior read-only integrity evidence stays bound to original host observation, not new clearance. Include any separately operator-authorized read-only supplemental host diagnostic scalars, actual exits, device mapping and scope, with sensitive paths/serials/raw logs kept private and no unsupported health claim. New integrity requalification only after actual root cause/mitigation is adjudicated. Save new validation.json and friction.json, seal new offline archive:

```bash
"$PY" -m scripts.qualify_contextual_utility seal --root "$RUN" --commit "$EXPECTED_HEAD" --archive "$RUN-offline-evidence.tar.gz" --receipt "$RUN/offline-archive-receipt.json"
```

Return original archive identity, reused retrospective hashes, exact new source and all CPU test exits, actual preflight plan and records, artifact preservation, new archive size/hash/manifest/member readback, actual scratch root. Distinguish deterministic corrected fixture validation from empirical qualification and from hardware readiness. Attach private archive. No remote write, no native approval creation, no inference, no PR, merge, closure or production change. **Stop at offline evidence delivery or storage blocker.** The original Phase B remains staged but not authorized and may not execute until separate Central adjudication of host integrity and actual corrected preflight, using a new approval bound to exact new plan and validation. Canonical GHDEV-10 COMMAND_SHAPE_FRICTION fields unchanged.
