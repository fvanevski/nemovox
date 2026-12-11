# Issue 81 — Slice 4 bounded continuation

Agent-executable instructions for the kickoff's exact candidate and instruction
blob. Role: build, Codex CLI or Antigravity interchangeably. Central owns
architecture, implementation, semantic adjudication and closure. Apply AGENTS.md.
This is the remaining portion of the original controlled diagnostic, NOT a new
slice, new experiment, or another full qualification run.

## Authority

Original executing commit: 9f6662d3ce27f9e223867cefdca2a3a18bc1afad
Original evidence head: 2d5b1c7d6fb25928f1e7614172b6c36f2677cee2
Accepted main: 70e8387c740d637087a8520e2104c2af38210986
Verify workflow blob: ad4761914b95b86127642a09afe70cf16cc4b16a

Retain all six completed synthetic CLI/Studio arms, four original whole ASR
preparations, accepted C1-C3/C5/C7/C8 evidence at original identity. Natural
corroboration remains PARTIAL_BLOCKED_NATURAL. No natural specimen search or
admission, corpus regeneration, full pipeline arm, whole recording acquisition,
new source planner, prompts, thresholds, production code, resource, model,
deployment, PR, merge, closure or promotion. Do not invoke the earlier full
campaign even though its diagnostic caller is corrected.

The earlier French context crop produced genuine terminal results from both
recognizers and both visual windows. Central's caller used the primary contract
validator on a supplementary observation. Corrected code validates the proper
type and reconstructs the original raw generation, compares actual crop/worker
PCM and independent receipt identity; no production validator change.

## T1 — Candidate and Verify

Kickoff supplies OWNER, BRANCH, TARGET, TREE, INSTRUCTION_PATH,
INSTRUCTION_BLOB, SLICE4_ARCHIVE. Verify actual session directory and canonical
authenticated origin fvanevski/nemovox. With the active Codex RTK prefix hook use
rtk proxy git, rtk proxy python, or rtk proxy bash for shell blocks from the
first command, preserving native evidence. Adapt to the actual authorized
harness if different. Do not test known-denied unprefixed commands.

Create a new private root; do not clean or switch the owner checkout.

~~~bash
SCRATCH="$(mktemp -d /tmp/nemovox-81-s4c.XXXXXXXX)"
chmod 700 "$SCRATCH"
WT="$SCRATCH/candidate"
git -C "$OWNER" fetch origin refs/heads/issue/81
git -C "$OWNER" rev-parse FETCH_HEAD
git -C "$OWNER" ls-remote --exit-code origin refs/heads/issue/81
git -C "$OWNER" cat-file -e "$TARGET^{commit}"
git -C "$OWNER" rev-parse "$TARGET:$INSTRUCTION_PATH"
git -C "$OWNER" worktree add --detach "$WT" "$TARGET"
cd "$WT"
git rev-parse HEAD
git rev-parse 'HEAD^{tree}'
git status --short
PY="$OWNER/.venv/bin/python"
STUDIO_PY="$OWNER/.venv-studio/bin/python"
REGISTRY="$(printenv NEMOVOX_MODEL_RESOURCES || true)"
test -n "$REGISTRY" || REGISTRY="$OWNER/configs/model-resources.local.json"
export PYTHONPATH="$WT/src:$WT"
mkdir "$SCRATCH/verify"
~~~

Apply the actual RTK route to these logical command shapes and capture logs.
Compare FETCH_HEAD, remote ref, local commit, tree and instruction blob against
kickoff before proceeding. Stop STALE/AUTHORITY_BLOCKED on mismatch.
Persist private shell bindings across calls and reassert PYTHONPATH after
any approved existing owner environment loading. No environment replacement.
Inspect the complete changed-path delta from original evidence head: only
scripts/qualify_caption_controlled.py, scripts/qualify_caption_source.py,
scripts/qualify_caption_continuation.py, tests/test_qualify_caption_controlled.py,
docs/source-reconstruction/CAPTION_EVIDENCE.md and this instruction.
No production src/, frontend, packaging or workflow changes.

~~~bash
for P in "$PY" "$STUDIO_PY"; do
  "$P" -c 'from pathlib import Path; import nvidia_transcribe as n; import scripts.qualify_caption_continuation as c; import scripts.qualify_caption_controlled as q; r=Path.cwd(); assert Path(n.__file__).resolve().is_relative_to(r/"src"); assert Path(c.__file__).resolve().is_relative_to(r/"scripts"); assert Path(q.__file__).resolve().is_relative_to(r/"scripts"); print(n.__file__,c.__file__,q.__file__)'
done
git diff --check 70e8387c740d637087a8520e2104c2af38210986...HEAD
git diff --exit-code 9f6662d3ce27f9e223867cefdca2a3a18bc1afad HEAD -- src web pyproject.toml .github/workflows/verify.yml
"$PY" -m compileall -q src scripts tests
"$PY" -m pytest -ra tests/test_qualify_caption_controlled.py tests/test_qualify_caption_refinement.py tests/test_moss_recording.py tests/test_source_captions.py tests/test_source_recovery.py
"$STUDIO_PY" -m pytest -ra tests/test_qualify_caption_controlled.py tests/test_studio_api.py
"$PY" -m pytest -m 'not gpu' -ra
"$STUDIO_PY" -m pytest -m 'not gpu' -ra
~~~

Use actual trusted exact-head Actions if already available; otherwise the
unchanged backend local Verify fallback above. Return individual exit codes,
actual test counts, skips/warnings, Python versions and candidate imports.
Prior frontend 16/16 plus build retained only with unchanged web, packaging
and workflow proof; do not call that fresh exact-head whole CI.
New deterministic validation must pass before live execution.

One consolidated pre-inference mechanical repair permitted only within the
five named Central-authored code/test/doc paths and only if demonstrably
semantics-preserving. Never change an assertion, policy, validation, geometry,
reference, model, attempt/resource guard or criterion. If repair needed,
publish ordinary non-force exact-parent commit, complete diff/readback,
rebind actual execution SHA/tree, rerun affected Verify. Substantive
defects stop with original evidence; routine safe shell/path corrections
are allowed and recorded without handback. No source changes after inference.

## T2 — Exact retained evidence and live state

Use only original Slice 4 archive:
SHA256 114b18d7d7f9becb5fb3cd35e278a44741748856abf53de4bccfed50cc154d5d
manifest SHA256 8bfa298cf89e2226e370c1c2b694f7b50042597df419b66b6b588b54f85096d8
469 payloads plus manifest. The staged producer authenticates every byte
and prior bindings. No need to rerun earlier predecessor authentication
campaigns or reupload their full archives. Preserve prior scratch and
archive read-only. Original generated media paths are in frozen.json;
if exact bytes have moved, use --media-root with the verified original
scratch-root layout (corpus/...). No regeneration/substitution. Missing
original bytes are a blocker, not authority to repeat inference.

Producer checks registry SHA, role bindings, Qwen4Snapshot identity,
MOSS _resource_identity, source challenger worker_identity and specialist
execution_identity(adapter,None) against the archive. No unsupported
check_available or FireRed use of source-recovery worker_identity. Read-only
resource identities do not authorize model acquisition by themselves.

Capture same pre/post actual observations as Slice 4. Required command shapes:
~~~bash
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
systemctl --user show nemovox-studio.service -p ActiveState -p SubState -p InvocationID -p MainPID -p ExecMainStartTimestampMonotonic
systemctl --user list-units 'nemovox-*' --all
ss -H -ltnp 'sport = :8001'
"$STUDIO_PY" -c 'from nvidia_transcribe.resource_lifecycle import ModelLifecycle; import hashlib; l=ModelLifecycle(); p=l.lock_path; j=p.with_name(p.name+".selected.json"); print("lock",p,"exists",p.exists()); print((p.stat().st_ino,p.stat().st_mode,p.stat().st_uid,hashlib.sha256(p.read_bytes()).hexdigest()) if p.exists() else None); print("selected_journal_present",j.exists())'
~~~
Confirm actual configured endpoint port first (prior 8001); if different
use verified port and preserve discrepancy. Capture actual Studio PID and
start via ps for observed MainPID. Record owned listener/journal/lock and
external process state. An unexpected selected journal/listener or unknown
prior attempt, resource identity conflict, insufficient capacity or ownership
failure must block affected acquisition. Do not stop/restart unrelated
services or Studio, change lock, port, endpoint, device, workers or config.

## T3 — One continuation-only invocation

Leave run-root leaf absent. Use this entrypoint ONCE after T1/T2:

~~~bash
cd "$WT"
"$STUDIO_PY" -m scripts.qualify_caption_continuation \
  --archive "$SLICE4_ARCHIVE" \
  --registry "$REGISTRY" \
  --run-root "$SCRATCH/qualification" \
  >"$SCRATCH/qualification.log" 2>&1
~~~

If verified original media moved, add --media-root "$VERIFIED_ORIGINAL_SCRATCH"
before the single invocation. Capture exit and elapsed, including failed
execution. Do not invoke internal child or earlier full campaign directly.
Producer authenticates/extracts original archive into private retained/,
binds original native/positive arm/source evidence, freezes remaining budgets,
executes French then Mandarin, captures journal-owned logs while each child
runs. Original French context is decoded/reconstructed and validated without
either worker invocation. Original FR visual records reused without model call.

Frozen physical plan:
- FR context: 0 new visual/independent/MOSS calls; validate exact old receipts,
  actual original media/crop/decoded PCM, and replay test-only admission.
- FR localized: one new supplementary MOSS and independent crop, 1.127 s.
- ZH two original oracle visual windows; reuse exact compatible earlier
  observations if available, otherwise actual Qwen4. One context crop
  4.285875 s and one localized crop 1.285875 s; one actual MOSS and
  independent worker each.
- Both scenes: only original test-only lexical fault on isolated native owner;
  actual specialist primary and objective-failure-only fallback if eligible.

Total three new supplementary MOSS/independent pairs; planned 6.69875 s
new crop PCM. Enforced caps 2 seconds FR and 6 seconds ZH (whole-second
ceilings). FR 0 new NInfer attempts; ZH <=8 actual attempts (two windows),
<=300 native wall seconds, <=120000 native work tokens. At most two MT
batches per scene, <=3 items/batch. Zero new whole-recording and complete
pipeline arms. Original observed campaign elapsed 1439 s leaves 12961 s
of original 14400 s; consumed FR per-arm time and work also deducted.
No reset or terminal overshoot waiver; no favorable retry, unknown-attempt
replay, recrop, new specimens, pipeline review, or model replacement.

Reference sidecars establish oracle geometry and explicitly test-only
faulty rows. Keep actual native/media/observations immutable. No correct
reference answer enters ordinary model inference. No fake model receipt.
Correct or incorrect recognition is evidence, not retry authority.
Test-only ordinary comparison disables caption authorization for the same
oracle-selected crop, not a new ordinary production planner experiment.
Do not equate oracle-localized capability with production recall, timing,
speaker assignment or natural generalization.

On blocker, preserve every terminal original and new receipt, status,
logs, meter and unknown state. Stop without restart/replay. If child
remains active reconcile actual process/lease terminal state before any
other acquisition or sealing. No kill to manufacture cost compliance.

## T4 — Evidence matrix and handback

Required evidence, not self-assessed PASS:

| Criterion | Artifact/observation | Identity/comparison | Privacy |
|---|---|---|---|
| C1 | verify logs/returns/imports/versions, exact git source/diff and workflow | current exact candidate, new typed validator/replay/budget regressions; unchanged production and frontend | private logs, screened checks |
| C2/C3 | archive-authentication.json, continuation-plan.json, resource-binding.json, original hashes, FR retained-visual-binding.json | all 469 payloads, original native and positive output hashes; two exact retained FR visual records and attempts | private, aggregate screened |
| C4 | each context/localized acoustic-intent.json, observations.json, test-only-admission.json if testable; fresh independent-state.json, independent.json and recognition/manifest.json, recording.contract.json, native-dialogue.raw.json, transcript.txt | original context raw/manifest/independent digests, actual parent/crop/worker PCM; three new crop receipts with exact geometry and resource identity | private |
| C5 | oracle-visual.json, oracle-projection-native.json, fault-omission.json and projection if testable, test-only-lexical-input.json, oracle-mt.json and test-only-lexical-mt.json if generated, diagnostic-status.json, continuation-result.json | actual test-only decisions, same isolated owner and timing, literal MT receipt and provenance; explicit unavailable outcomes | private |
| C6 | continuation-plan.json natural_status | original PARTIAL_BLOCKED_NATURAL remains | screened |
| C7 | per-role frozen.json, launch-intent/terminal, meter.json, native terminal journals, independent-state.json, volatile-owned original log captures, qualification log/exit, host pre/post | zero full arms/whole ASR, FR zero new visual/context, three fresh crops, all terminal and within remaining bounds, owned restoration; native start/done coverage separately | private, screened aggregate |
| C8 | private archive/manifest and four screened evidence files, git publication readback | exact byte inventory and direct parent actual executing head | both |

For each geometry preserve actual recognizer rows and exact reference match
separately, co-recognition, actual positive admission/withholding and ordinary
vs caption test-only decisions; distinguish observed literal agreement from
speech truth. Report lexical owner eligibility, actual MT availability and
counts from original produced rows. Missing or unexecuted is not zero/PASS.
Native log coverage is independently copied rows hash-bound by
native_start_sha256/native_log_sha256; preserve explicit capture missingness,
do not invent full successful wire request/response bodies. Prior 49 terminal
attempts/47 captured pairs remain at original identity, not new work.

Capture post-run same GPU/unit/Studio/listener/journal/lock comparison.
No unrelated changes. Preserve non-restoration/unknown as blocker.

EVIDENCE_ARCHIVE_REQUIRED=yes
PRIVATE_ARCHIVE_UPLOAD_REQUIRED=yes

Seal one incremental private tar.gz containing required new outputs,
actual receipts/commands/logs/exits, verification and host bindings.
Exclude qualification/retained/ (already authenticated original packet),
media/WAV/crop bytes, images, weights, venvs, unrelated files and secrets.
Record omitted media/PCM digests; keep original and new necessary private
assets until adjudication. No duplicate 469-payload archive. Include
manifest every relative payload path, bytes, SHA256; regular files only,
safe unique paths, verify every member independently. Return archive and
manifest paths/hashes, count. Public packet no dialogue, private host
paths, raw model receipts, secrets or media.

Publish exactly four screened files on issue/81:
.handoff/issue-81/evidence/slice-4-continuation/summary.json
.handoff/issue-81/evidence/slice-4-continuation/checks.json
.handoff/issue-81/evidence/slice-4-continuation/friction.yaml
.handoff/issue-81/evidence/slice-4-continuation/manifest.json

Summary: exact executing commit/tree, prior archive identity, geometry
dispositions, counts/cost/bounds, natural missingness, resource restoration,
new private archive SHA/manifest SHA/count, actual blockers. Use screened
allowlist, never raw diagnostic objects. Manifest binds other three
files' SHA/size; Git tree binds manifest. Authenticate remote executing
parent immediately before non-force evidence-only commit/push. Read
back exact ref, commit, parent, tree, complete diff and all four bytes.
No PR/main/activation/closure. Remove only clean disposable candidate
worktree when safe, otherwise leave isolated. Never remove retained assets.

Canonical friction block (even when empty):

~~~yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
~~~

For each event: scenario, requested_shape, effective_shape,
rewrite_provenance, event_kind, execution_effect, correction_or_annotation,
replacement_shape, recipe_reference, resource_reference, contract_conflict,
durable_gap_candidate. Earlier supplementary mismatch is known Central
producer defect; classify actual current events and carryover, not a generic
new command recipe. Correct safe routine shell/path errors and annotate.

Return actual harness/version/role, execution SHA/tree, repair delta if any,
C1-C8 dispositions, original/new work separately, geometry and lexical
diagnostic results, private archive and screened publication identities,
friction, restoration and blockers. Strongest terminal state
COMPLETE_ORACLE_PENDING_CENTRAL / PARTIAL_BLOCKED_NATURAL. Stop; Central owns
final semantic disposition, nonpromotion and issue closure.
