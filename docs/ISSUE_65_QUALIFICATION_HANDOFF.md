# Issue #65 — consolidated offline qualification and retained-evidence recovery

## 1. Authority and completion boundary

Repository fvanevski/nemovox; parent roadmap #64; implementation issue #65; existing branch issue/65. The kickoff supplies the exact campaign HEAD, tree and this file's blob. Its parent implementation identity is f08244325a583bcacfafab14637675474efcb840. This instruction-only successor does not change the implementation or test code. Control/main is 74de2dbdb93b32aac3b7b7c688fbcea323aeef37. Read AGENTS.md, docs/SEMANTIC_EVIDENCE_FOUNDATION.md, .github/workflows/verify.yml, and this file at the admitted campaign HEAD. Read the current issue #65 scope and #64 roadmap. Accepted #62 deployment is at 0cf08c862b368b6804918fda2300f6d0239f03e4; its [final acceptance](https://github.com/fvanevski/nemovox/issues/62#issuecomment-7490223213) is authority only for that historical scope. Original comparative replacement gate NOT PASSED; do not re-litigate or promote it.

LOCAL_AGENT_PRIMARY=build (ordinary caller-owned isolated Verify, restricted to execution and evidence). The task writes scratch fixtures, materializes a checkout, and builds private archives. It is not a typed PR target, an old V1 lifecycle gateway, or a semantic implementation delegation. Record actual role, OpenCode version, session ID if exposed, launch directory, and applicable live permissions. Use native tools; raw rtk proxy is permissible when required by current harness for full evidence, except where literal fidelity is required. Do not change role/plugin/config to bypass a denial.

SOURCE_REMOTE_UPDATE=forbidden
EVIDENCE_REMOTE_UPDATE=forbidden
REMOTE_UPDATE=forbidden
EVIDENCE_ROOT=none (private host scratch only; no repo-relative publication)
EVIDENCE_PACKET_REQUIRED=yes
EVIDENCE_ARCHIVE_REQUIRED=yes
PRIVATE_ARCHIVE_UPLOAD_REQUIRED=yes
DELIVERY=one operator-attached screened private tar.gz covering all criteria; no GitHub evidence commit or separate redundant archive.

Authorized: fetch existing refs, create detached worktree and unique private scratch, use existing project/Studio interpreters or isolated disposable dependencies, npm ci in the detached worktree, CPU-only tests, read-only retained artifact recovery and exact-byte copies, offline exporter/assessor/manifest execution, evidence packaging. Resolve ordinary shell/path/import/environment/tool-version issues and retry a failed setup or invocation only when cause and correction are recorded. Continue independent checks after a failure. Do not edit tracked candidate source, tests, CI, prompts, schemas, docs, production config, or history; do not modify owner environments, install global packages, run real model inference, download models, run evaluation run/replay-supplement, resume production jobs, start/restart/stop live services, acquire model resources, delete old artifacts, change GPU allocation, create issues/PRs, merge/deploy or close. No test weakening, favorable resampling or silently selecting a different target. No agent recommendation of merge or empirical promotion. Central owns all substantive fixes and subsequent issue decisions.

## 2. Exact materialization and evidence roots

Launch directory /workspace/nvidia-transcribe (OWNER). All later commands use explicit tool workdir, with a persistent shell variable record or re-source a private campaign env file. From OWNER, inspect actual remote URL (redact credential-bearing URLs), current HEAD/tree, status and owner worktree path inventory. Owner need not be clean; preserve its actual state and do not switch, reset, clean, stash or pull it. Confirm origin points to fvanevski/nemovox. Obtain live remote branch/main heads using `git ls-remote origin refs/heads/issue/65 refs/heads/main`. If candidate branch differs from kickoff, return STALE for candidate work, no substituted execution. Record any main drift; if base cannot be qualified, report affected control-plane criterion BLOCKED. Fetch only named branch:

```bash
git fetch --no-tags origin refs/heads/issue/65
git rev-parse FETCH_HEAD
git cat-file -t "$CANDIDATE_SHA"
```

Require FETCH_HEAD == kickoff CANDIDATE_SHA and object type commit before worktree creation. Authenticate kickoff tree/blob after fetch, not by stale local names. Allocate a private collision-safe root outside every Git checkout (SW-01); preferably owner-approved /tmp with sufficient available space, or fresh private sibling under /workspace if necessary. Do not reuse existing root or recursively delete a collision. Capture actual absolute values privately; use symbolic paths in portable evidence unless identity requires them.

```bash
umask 077
OWNER=/workspace/nvidia-transcribe
SCRATCH="$(mktemp -d /tmp/nemovox-65-qualification.XXXXXXXX)"
WORKTREE="$SCRATCH/candidate"
RAW="$SCRATCH/raw"
DELIVERY="$SCRATCH/nemovox-65-evidence"
mkdir "$RAW" "$DELIVERY"
mkdir "$RAW/logs" "$RAW/frozen" "$RAW/bundles" "$DELIVERY/receipts" "$DELIVERY/cases"
git -C "$OWNER" worktree add --detach "$WORKTREE" "$CANDIDATE_SHA"
```

Candidate workdir:
```bash
git rev-parse HEAD
git rev-parse 'HEAD^{tree}'
git rev-parse HEAD:docs/ISSUE_65_QUALIFICATION_HANDOFF.md
git status --short
git diff --name-status --no-renames 74de2dbdb93b32aac3b7b7c688fbcea323aeef37 HEAD
git diff --check 74de2dbdb93b32aac3b7b7c688fbcea323aeef37 HEAD
git diff --name-status --no-renames f08244325a583bcacfafab14637675474efcb840 HEAD
```

Require kickoff HEAD/tree/blob, clean tracked source, last diff exactly this instruction file added. Record all outputs/exits and base/candidate workflow digests. If mismatch, stop affected identity-dependent work. Record exact relevant executable/versions; inspect user-local effective environment only for actual required variable names and presence, never dump full env/secrets. Preserve source/runtime differences. Read-only owner evidence includes before/after HEAD/tree/status, no change to production registry/lifecycle or service; avoid unnecessary live service probes. Existing owner changes or autonomous unrelated churn are not yours; report observed differences rather than claiming total host stasis.

## 3. Deterministic qualification (E1–E3)

No trusted base Actions workflow existed; the candidate adds one. Local verification is the independently Central-specified command route, not candidate CI self-certifying. Execute actual tests on the admitted detached worktree, not from owner's editable installation. Record actual stdout/stderr, command/workdir/env identity, start/end UTC and producer exit for every command. A simple capture helper in a private Bash script is allowed (never mask failure through tee):

```bash
run_check() {
  local name="$1"; shift
  local rc
  printf 'start=%s\n' "$(date -u +%FT%TZ)" > "$RAW/logs/$name.receipt"
  if "$@" > "$RAW/logs/$name.log" 2>&1; then rc=0; else rc=$?; fi
  printf 'end=%s\nexit=%s\n' "$(date -u +%FT%TZ)" "$rc" >> "$RAW/logs/$name.receipt"
  return "$rc"
}
```

Invoke each independently; preserve original failed logs/receipts with unique retry names. Do not enable shell errexit across the whole campaign in a way that skips independent checks. Keep raw logs private, sanitize portable copies. Use candidate root, set PY="$OWNER/.venv/bin/python", STUDIO_PY="$OWNER/.venv-studio/bin/python", PYTHONPATH=src:., PYTHONDONTWRITEBYTECODE=1; verify actual interpreter exists before use. Avoid any real resource config in test env: use unset NEMOVOX_MODEL_RESOURCES and NEMOVOX_LIFECYCLE_CONFIG for CPU tests, and isolated Studio job/upload dirs inside scratch. Do not alter operator environment; use subprocess env. Set TMPDIR to fresh scratch child if useful. Record dependency versions (Python, pytest, FastAPI, Starlette, python-multipart, httpx, openai, PyYAML) without package index credentials. From candidate root:

```bash
PYTHONPATH=src:. "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.evaluate_semantic_review as e, scripts.semantic_evidence as s; root=Path.cwd().resolve(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert Path(e.__file__).resolve().is_relative_to(root/"scripts"); assert Path(s.__file__).resolve().is_relative_to(root/"scripts"); print(nvidia_transcribe.__file__, e.__file__, s.__file__)'
PYTHONPATH=src:. "$STUDIO_PY" -c 'from pathlib import Path; import nvidia_transcribe.studio_api as s; assert Path(s.__file__).resolve().is_relative_to(Path.cwd().resolve()/"src"); print(s.__file__)'
PYTHONPATH=src:. "$PY" -m compileall -q src scripts tests
ffmpeg -version
ffprobe -version
```

For Studio import set `NEMOVOX_STUDIO_JOBS=$SCRATCH/studio-jobs NEMOVOX_STUDIO_UPLOADS=$SCRATCH/studio-uploads` (module-level app may create directories); no live server. If interpreter lacks a dependency, prefer an existing qualified environment; or create isolated scratch venv from available Python >=3.12 (prefer 3.13 matching workflow) and install only declared ordinary CPU/Studio test dependencies: `"$NEW_PY" -m pip install -e "$WORKTREE[studio]" pytest` where NEW_PY is the new venv's bin/python, bracket expansion quoted. If this is needed, record source metadata and package versions, ensure no model packages/assets or owner env mutation. No broad dependency upgrades, global install or blind reattempt; missing required tools remain BLOCKED. A combined interpreter satisfying both sets of deps is preferred when available. If separate interpreter coverage is needed, use actual collected node IDs and explicit disjoint partitions; do not conflate suite names with distinct nodes. E.g. full suite using STUDIO_PY when it can collect and run all nodes, plus ordinary PY focused/core coverage, or:
```bash
PYTHONPATH=src:. "$PY" -m pytest -m 'not gpu' --collect-only -q --ignore=tests/test_studio_api.py --ignore=tests/test_studio_export_api.py
PYTHONPATH=src:. "$PY" -m pytest -m 'not gpu' -ra --ignore=tests/test_studio_api.py --ignore=tests/test_studio_export_api.py
PYTHONPATH=src:. "$STUDIO_PY" -m pytest -m 'not gpu' --collect-only -q tests/test_studio_api.py tests/test_studio_export_api.py
PYTHONPATH=src:. "$STUDIO_PY" -m pytest -m 'not gpu' -ra tests/test_studio_api.py tests/test_studio_export_api.py
```
Partition example applies only if actual collection supports that boundary; account for all tests including other Studio imports. Record combined collection/union vs complete actual source inventory, no unexplained omissions, duplicates within coverage accounting, collection errors or skipped requirements. When using a unified interpreter:
```bash
PYTHONPATH=src:. "$VERIFY_PY" -m pytest -m 'not gpu' --collect-only -q
PYTHONPATH=src:. "$VERIFY_PY" -m pytest -m 'not gpu' -ra
```
Use `--junitxml="$RAW/logs/<unique>.xml"` on focused/full execution where useful, keep actual XML and logs. Focused coverage (not a substitute for full suite):
```bash
PYTHONPATH=src:. "$PY" -m pytest -m 'not gpu' -ra tests/test_semantic_evaluation.py tests/test_semantic_evidence_foundation.py tests/test_specialist_translation.py tests/test_recording_review.py tests/test_connected_units.py tests/test_deferred_review.py tests/test_offline_rerender.py tests/test_final_integration_evaluation.py
PYTHONPATH=src:. "$STUDIO_PY" -m pytest -m 'not gpu' -ra tests/test_studio_api.py tests/test_studio_export_api.py tests/test_studio_exports.py
```
Use correct actual qualified interpreter if the example paths are not available. Verify required collected/executed tests for native atomic/failure/tampered evidence, selected text conservation, integrated fake transports, source admission, private manifest, host/mutation/upload limits and cancellation. Distinguish real subprocess vs mocked transport. For failure, preserve traceback, exact failing node, decisive actual source lines and environment/fixture identity; no source repair. Cancellation: require actual live descendants terminated; zombie vs non-reaping PID1 is not permission to ignore live stopped processes. On failure retain process-state observations without killing unrelated processes.

Frontend workdir "$WORKTREE/web": authenticate package-lock hash and Node/npm actual versions; prefer Node 22 >=22.12.0 (Vite and plugin-react locked engines also admit ^20.19.0 or >=22.12.0; Vitest actual engine constraints apply). Use a suitable already-installed version or report mismatch. Run:
```bash
node --version
npm --version
npm ci
npm test
npm run build
```
npm ci only under detached worktree, using existing authorized ordinary package dependency sources/cache, never production node_modules or global install. If network/cache blocked, use independently lock-identical existing dependencies via safe private copy only if actual dependency identity and provenance established; record as non-CI installation evidence and keep clean-install criterion separate. No lockfile edits, skip or substitute successful prior frontend tests since frontend code changed. Check import origins, test/build exits, counts and warnings, no tracked source mutations. Explicitly assess candidate workflow command coverage, read permissions, exact-head checkout and delta checks, dependency and runner parity, no secrets/self-hosted privileges. Local Linux host execution is not proof that GitHub Actions executed, and nonmatching Python/Node version is not runner parity. Do not dispatch a workflow or open PR.

Security residuals: record precise test outcomes and actual code boundary; aggregate retained storage, concurrent authorized uploads, downloader redirect/DNS egress are scoped residuals in foundation doc. No live network attack, arbitrary local private destination probe, cleanup or architecture change. No source defect remediation by agent. Continue artifact recovery even if deterministic suite fails, unless compromised imports/identity or unsafe execution of affected exporter; in that case recover originals without invoking the unsafe producer.

## 4. Recover retained native evidence (E4)

Purpose: authenticate existing output artifacts, not produce new scored inference. Start from accepted #62 final deployed FR and JA ordinary witnesses, not an older favorable rerun. FR media identity 954cbeb0f59d0cad438e43f41c5faed8764b51a4b377b99db7b04c47a1f6cfdf (39 s; historically /workspace/nvidia-transcribe/outputs/audio/fr/fr_0316_0355_child_voices.wav); JA f9c73596d3c386928e4704657af4755f71ee592f3089da7bea41dbbb9e59be94 (240.03146 s; historically /workspace/nvidia-transcribe/outputs/issue56-ce.KQWNxOsJ/media/studio0.mkv). Final deployed #62 accepted counts FR 12 and JA 68 occurrences; 14 and 70 cues per format; 8 and 30 native attempts (JA 19 text +11 visual). These are historical discriminators, not acceptance targets for arbitrary retained runs. The actual final artifact paths are not established centrally. Recover exact run IDs from retained #62 handbacks/manifest/job records, including final accepted operational archive digest d28d5ad7c9e3ffaefd85360e9361a8fda737bce5f0a17751e304073f37ae3ff4 and semantic archive digest 1675c8e8d89ecda88a8ec58cbe0b825b38336f0525d373609ae2c921d4f0ce30 when present. Match actual hashes and identities against historical receipts; do not assume any file with same language/name is the accepted run. Those earlier portable projections lacked 80 primary/proposal/timing/speaker fields; retrieve actual originals rather than repeating guessed projections.

Bounded discovery under OWNER/outputs, OWNER/outputs/studio/jobs and specifically retained #62/60/57 qualification roots plus verified effective Studio job root if different. Use known archive/member indexes and existing manifests first. A bounded discovery command from OWNER:
```bash
find "$OWNER/outputs" -type f \( -name translated.contract.json -o -name translation-review.checkpoint.json -o -name translation.checkpoint.json -o -name subtitles.metadata.json \) -print
```
Do not traverse weights, entire home or unrelated repos; do not follow symlinks or extract arbitrary tar members. If a relevant retained root is external, read only identified files. For retained archives list members first and reject unsafe/duplicate names, links or traversal; read exact relevant members into a fresh private root, preserve original archive hash. Record corpus inventory: stable alias, origin run/source/config/runtime/media identity as established, language, original artifact availability and hash/size, phase and exposure, accepted historical receipt link, any ambiguity. Include actual FR/JA from #62 if retained and one suitable current-schema retained Mandarin case if available; choose by provenance, latest accepted compatible actual execution and coverage, not favorable outcome. Record available FR/JA/ZH inventory and why chosen/not chosen. For older schemas/other serving engines, keep separate diagnostic historical identities; do not relabel or migrate artifacts to satisfy current exporter. No expectation of complete historical recovery; if no compatible Mandarin case, record MISSING, supporting earlier trace only at actual identity. Do not manufacture new inference. If one retained run has multiple versions, freeze provenance-based selection before looking at quality. Limit first pass to one actual accepted deployed FR, one actual accepted deployed JA, one compatible ZH; an additional already-retained complete atomic/deferred/failed witness only if needed to exercise a boundary not represented. Negative evidence stays included. No all-history campaign.

For each admitted recording assign safe alias fr-deployed, ja-deployed, zh-retained or distinct documented alias. Locate translated.contract.json, translation-review.checkpoint.json, translation.checkpoint.json (optional but necessary for failed connected MT denominator), subtitles.metadata.json, exact SRT/ASS paths from metadata files basenames in same job root; reject path traversal/stale symlink, do not pick arbitrary glob when manifest absent. Also record relevant native recording.contract.json, retained generation/manifest, source interpretation/presentation observations, model-attempt/native terminal and prior run receipts where available. Hash actual input bytes before copy, copy to new private frozen alias directory, verify matching hashes, preserve source original bytes. Check original file hashes again after copy/execution; if active/mutated record snapshot invalid and preserve evidence, never freeze live moving state as terminal run. No replay/resume/rerender on originals. Do not transfer media. Historical execution provenance is separate from new exporter SHA.

## 5. Offline exporter and assessment (E5–E6)

Use candidate root, actual qualified PY, exact CANDIDATE_SHA and no model execution. Set input variables to frozen copies in "$RAW/frozen/<alias>", no output leaf pre-creation. Reuse actual CLI contract from foundation doc. Required paths/hashes; optional pairs only if real admitted files. Concrete Bash argument construction, for each alias:
```bash
hash_file() { sha256sum "$1" | cut -d ' ' -f 1; }
CONTRACT="$FROZEN/translated.contract.json"
CHECKPOINT="$FROZEN/translation-review.checkpoint.json"
BUNDLE="$RAW/bundles/$ALIAS"
args=(--contract "$CONTRACT" --contract-sha256 "$(hash_file "$CONTRACT")"
      --checkpoint "$CHECKPOINT" --checkpoint-sha256 "$(hash_file "$CHECKPOINT")"
      --source-root "$WORKTREE" --expected-commit "$CANDIDATE_SHA" --output "$BUNDLE")
# Set MT_CHECKPOINT, METADATA, SRT, ASS to exact frozen file paths, or empty if unavailable.
for spec in mt-checkpoint:MT_CHECKPOINT metadata:METADATA srt:SRT ass:ASS; do
  key="${spec%%:*}"; var="${spec#*:}"; file="${!var}"
  if [[ -n "$file" ]]; then args+=(--"$key" "$file" --"$key"-sha256 "$(hash_file "$file")"); fi
done
PYTHONPATH=src:. "$PY" -m scripts.evaluate_semantic_review export-foundation "${args[@]}"
PYTHONPATH=src:. "$PY" -m scripts.evaluate_semantic_review verify-foundation --bundle "$BUNDLE"
```
Capture per-alias actual exit, traceback, scope, source identity, manifest verification and absent_inputs. Do not pre-create BUNDLE or override an existing output. If exporter fails, retain original inputs and traceback; run independent read-only comparator replay with a fresh path to distinguish boundaries when safe:
```bash
PYTHONPATH=src:. "$PY" -m scripts.evaluate_semantic_review replay-comparisons --contract "$CONTRACT" --contract-sha256 "$(hash_file "$CONTRACT")" --checkpoint "$CHECKPOINT" --checkpoint-sha256 "$(hash_file "$CHECKPOINT")" --output "$RAW/bundles/$ALIAS-comparator.json"
```
Use existing audit only if necessary for failed/unbound attempts, exact same hashes, fresh private path:
```bash
PYTHONPATH=src:. "$PY" -m scripts.evaluate_semantic_review audit --contract "$CONTRACT" --contract-sha256 "$(hash_file "$CONTRACT")" --checkpoint "$CHECKPOINT" --checkpoint-sha256 "$(hash_file "$CHECKPOINT")" --output "$RAW/bundles/$ALIAS-request-audit.json"
```
Do not repair exporter, fabricate fields, reserialize originals, skip validators, remove negative rows, substitute a successful smaller clip, or start models. A synthetic test PASS is not actual native export PASS; a contract-only MT report is not proof of no failed optional attempts. Full successful export only with verified current native bindings and emitted artifact reconciliation; partial explicit missing states are legitimate but do not satisfy missing coverage. If existing artifacts are incompatible, record exact schema/validator failure and separate applicability from implementation defect.

For every compatible retained run report exact occurrence and decision denominators, actual compared/failed/deferred/no-comparison/not-established counts, actual speaker/timing availability (never count null as distinct speaker), atomic allocations, primary/proposal/selected field availability, MT attempt counts by required/connected, adapter, native state, terminal length/stop/cache/output counters, missing optional receipt count, disposition and physical event counts by format, strict choice vs meaning-priority repair nominations, actual selected outcomes, budget limitations and observed vetoes. Record disagreements or unresolved cases with evidence. Preserve native attempt and cost receipts if available, not estimates. A native length state is not automatically material semantic truncation; a missing comparison is not proof of no request. Preserve unbound request receipts locally. For causal discussion distinguish source, MT adequacy, proposal adequacy, elicitation, discrimination, deterministic selection, downstream veto/rollback, delivery; earliest demonstrable boundary vs hypothesis. Known #62 comparative-funniness, untranslated terminology, uncertain destination, prospective harm and uncertain lyric residuals are historical diagnostic anchors, not mandatory expected failures. Report whether retrievable and identity match, not force reproduction.

Independent assessment: retain assessment-cases.json unchanged and separate from findings/mapping. Recover independently authored pre-existing human/source-relative labels only if exact case binding/exposure and source evidence are established. Do not create new model-generated grades or rebrand agent interpretations as independent labels. Do not retrospectively remap labels from a different alternative or run. If no admissible labels, report independent labels unavailable and prepare frozen A/B cases for Central/operator assessment; not an empirical failure, but no source-relative score/first-boundary assertion beyond existing evidence. For admissible label document in actual schema, run from candidate root:
```bash
CASES="$BUNDLE/assessment-cases.json"
EVIDENCE="$BUNDLE/decision-evidence.json"
PYTHONPATH=src:. "$PY" -m scripts.evaluate_semantic_review assess-foundation --cases "$CASES" --cases-sha256 "$(hash_file "$CASES")" --evidence "$EVIDENCE" --evidence-sha256 "$(hash_file "$EVIDENCE")" --labels "$LABELS" --labels-sha256 "$(hash_file "$LABELS")" --source-root "$WORKTREE" --expected-commit "$CANDIDATE_SHA" --output "$RAW/bundles/$ALIAS-assessed"
PYTHONPATH=src:. "$PY" -m scripts.evaluate_semantic_review verify-foundation --bundle "$RAW/bundles/$ALIAS-assessed"
```
Use actual grade/label authority in docs. Preserve unlabeled IDs and explicit unknowns. No reference leakage, no post-result selection. If label reconciliation is unexercised on actual labels, synthetic regression coverage remains distinct. Central performs independent semantic interpretation and issue prioritization; local agent reports grounded observations, competing explanations and missing inputs, not an implementation issue or new policy.

## 6. Evidence matrix (required unless designated supporting)

| Criterion | Required portable artifact and primary observation | Identity/comparison | Privacy |
|---|---|---|---|
| E1 exact source and authority | receipts/source-identity.json; remote heads, fetch/admitted HEAD/tree/blob, complete diff inventory, delta whitespace, before/after owner and candidate tracked status, actual interpreter/module identities | kickoff exact SHA/tree/blob, base, parent implementation; no changed tracked bytes | sanitized |
| E2 deterministic correctness and control-plane | receipts/checks.json; exact invocation/exits, complete collection/partition mapping, focused/full CPU/Studio results, actual logs or JUnit, dependency versions, npm ci/test/build and workflow/diff inspection | same admitted candidate; actual interpreter and lock, skips/failures explicit; no candidate CI self-certification | sanitized |
| E3 security regressions | receipts/security.json; required test-node outcomes, relevant denial/no-write and positive route/headers/preflight/cancellation observations from actual tests, exact remaining gaps | candidate; distinguish synthetic from actual process | sanitized |
| E4 original artifact recovery | receipts/corpus.json; retained source/run provenance, language, exact original file hash/size, matching prior receipt and freeze before/after; availability and scope | accepted #62 actual identities vs separately identified historical cases, not substituted | private screened |
| E5 native export and actual receipt qualification | receipts/exports.json; command/exit, native validator failures, original hashes, local bundle manifest and verify result, actual counts and decisive original structured evidence for source/MT/decision/physical allocation (selected bounded extracts); explicit absent fields and failed hypotheses | admitted original frozen inputs + actual exporter source; separate provenance and projection | private screened |
| E6 independent review inputs | cases/<alias>-assessment-cases.json (bounded screened cases or explicit omission inventory); cases/<alias>-decision-extract.json with exact occurrence/owner/source/primary/proposal/selected, comparative findings, request hashes, verdict/veto and relevant MT/physical receipts for Central; receipts/attribution.json; existing valid labels/assessment summary only if available, separate | freeze A/B before opening mapping; provenance and source truth limitations; no invented labels | private screened |
| E7 integrity/delivery | receipts/summary.json, receipts/friction.yaml, manifest.json, archive external SHA/bytes, privacy review, safe inventory equality | candidate identity and per-artifact producer identity; original private host material explicitly distinguished | private screened |

Supporting: preexisting #62 accepted native runtime smoke/serving release evidence at original identities; package/host context not material to exact execution; older source/schema artifacts; actual source/audio evidence unavailable to Central explicitly recorded. Do not run fresh live GPU to fill supporting evidence. All required observations either present or typed FAIL/BLOCKED/MISSING/NOT_APPLICABLE with decisive reason. A blocked criterion remains open, not passed by agent summary. Preserve original raw evidence locally for Central-directed follow-up, especially if the staged implementation fails.

## 7. One private delivery, no remote writes

Use one screened portable archive, not full raw host bundle trees. Raw frozen originals and complete exporter bundles (including all raw model request/response and checkpoint material) stay mode-protected in RAW on host. The user's requested private Central review warrants bounded task-relevant source/alternative/selected text and decoded findings/receipts from the admitted cases, not blanket upload of full transcripts or model traces. Include only necessary exact decoded case/owner allocations and bounded structured evidence, hash/size receipts and appropriate source-relative context for review. Preserve original receipt values; mark projection and excluded raw bytes as such, never claim Central can independently rehash omitted bytes. For short retained diagnostic clips, the frozen assessment cases may be provided where screened and necessary; for larger recording use bounded predeclared complete atomic cases, include previously accepted diagnostic anchors where authenticated, retain denominators and full case inventory locally and report selection/exclusions. Never include credentials, full raw provider payloads, hidden reasoning/log traces, reversible prompt tokens, media, weights, env dumps, full home paths, private backups or unrelated dialogue. If required source-relative evidence cannot be safely shared, mark the relevant claim BLOCKED for Central and retain exact originals. Do not silently redact a frozen case file and claim same case SHA; use a distinct explicitly labeled projection/digest with original digest retained. Do not copy whole original bundle recursively into delivery. Independent labels and mapping separate; don't open mappings for blind assessment before freezing labels. No external LLM calls. No GitHub publication, even of a sanitized packet, in this campaign.

Prepare all named portable artifacts, including decisive logs or sanitized lossless test-result receipts and a per-artifact criterion mapping/limitations. Record exact retained original paths privately in local manifest, use stable aliases in portable report. Full raw logs remain private on host. Screen *every* deliverable file (including logs/JSON/XML) for secrets, identifiers and prohibited content. Record omissions and redactions. Freeze explicit inventory in receipts/inventory-review.json (list relative safe payload paths excluding itself and manifest, criterion mapping, review disposition and privacy limitations). No symlinks/hardlinks, directory recursion outside named delivery root, duplicate/unsafe names, or extra members. Use this exact sealing command with delivery root already screened; it does not perform content sanitization. Run from scratch parent; preserve verification stdout outside the packet.

```bash
"$PY" - "$DELIVERY" "$CANDIDATE_SHA" <<'PY'
import hashlib, json, pathlib, stat, sys
root=pathlib.Path(sys.argv[1])
sha=sys.argv[2]
manifest=root/"manifest.json"
if manifest.exists(): raise SystemExit("manifest already exists")
review=json.loads((root/"receipts/inventory-review.json").read_text())
allowed=set(review["approved_payload_paths"]) | {"receipts/inventory-review.json"}
files=[]
for p in sorted(root.rglob("*")):
    s=p.lstat()
    if stat.S_ISDIR(s.st_mode): continue
    if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1: raise SystemExit("unsafe member")
    rel=p.relative_to(root).as_posix()
    if any(part in (".","..") for part in pathlib.PurePosixPath(rel).parts): raise SystemExit("unsafe path")
    p.chmod(0o600)
    data=p.read_bytes()
    files.append({"path":rel,"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest(),
                  "criterion":review["criterion_by_path"].get(rel,"E7" if rel=="receipts/inventory-review.json" else None)})
if {f["path"] for f in files} != allowed or any(f["criterion"] is None for f in files):
    raise SystemExit("payload allowlist/criterion mismatch")
with manifest.open("x",encoding="utf-8") as f:
    json.dump({"schema":"nemovox-65-qualification-handback/v1","candidate_sha":sha,"files":files},f,indent=2)
manifest.chmod(0o600)
PY
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
ARCHIVE="$SCRATCH/nemovox-65-qualification-$RUN_ID.tar.gz"
test ! -e "$ARCHIVE" && test ! -L "$ARCHIVE"
tar -C "$SCRATCH" -czf "$ARCHIVE" "$(basename "$DELIVERY")"
chmod 600 "$ARCHIVE"
"$PY" - "$ARCHIVE" "$(basename "$DELIVERY")" <<'PY'
import hashlib, json, pathlib, sys, tarfile
archive=pathlib.Path(sys.argv[1]); prefix=sys.argv[2]+"/"
with tarfile.open(archive,"r:gz") as t:
    members=t.getmembers(); names=set(); data={}
    for m in members:
        name=m.name.rstrip("/")
        p=pathlib.PurePosixPath(name)
        if name in names or p.is_absolute() or ".." in p.parts or (name!=prefix[:-1] and not name.startswith(prefix)):
            raise SystemExit("unsafe/duplicate archive member")
        names.add(name)
        if m.isdir(): continue
        if not m.isreg() or m.mode & 0o077: raise SystemExit("unsafe file/mode")
        data[name[len(prefix):]]=t.extractfile(m).read()
    manifest=json.loads(data.pop("manifest.json"))
    expected={f["path"]:f for f in manifest["files"]}
    if len(expected)!=len(manifest["files"]) or set(data)!=set(expected): raise SystemExit("archive inventory mismatch")
    for name,b in data.items():
        if len(b)!=expected[name]["bytes"] or hashlib.sha256(b).hexdigest()!=expected[name]["sha256"]:
            raise SystemExit("archive digest mismatch: "+name)
    print("verified_payloads",len(data),"regular_members",len(data)+1,"directory_members",sum(m.isdir() for m in members))
print("archive_bytes",archive.stat().st_size,"archive_sha256",hashlib.sha256(archive.read_bytes()).hexdigest())
PY
```

Stop if any command fails; fix only packaging of the existing private packet, not evidence values. Preserve frozen payload and successful seal; if archive was created but failed seal, select fresh archive name, do not overwrite. Handback exact archive path, byte count and full SHA256 plus host-private retention root. User attaches exactly this archive to Central in same conversation; local path alone is not delivery. No separate redundant tarball or branch push. Report privacy redactions/omissions and whether Central can adjudicate each criterion independently. Do not claim delivered until user attaches. Retain all scratch and original evidence; no cleanup required.

## 8. Required terminal handback

Return compact actual result:
- LOCAL_AGENT_PRIMARY, actual version/session/launch workdir, SOURCE_IDENTITY (candidate HEAD/tree/blob, base and owner before/after), exact diff and no tracked mutations; final remote head read-only (STALE if advanced).
- E1..E7 each PASS / FAIL / BLOCKED / MISSING / NOT_APPLICABLE, artifact paths, actual commands/exits, decisive observations, coverage and limitations. Required missing evidence is not PASS. Candidate CI not executed, independent host evidence separate.
- Corpus coverage per FR/JA/ZH actual original identities and exporter result, missing labels/receipts and provenance; material failures and competing explanations, not automatic linguistic truth. No new inference; historical #62 disposition unchanged. Source, production/config/service/model, original data and remote mutations: report actual yes/no/unknown.
- FINAL=PASS_CANDIDATE_ENGINEERING_EVIDENCE (only complete required engineering execution and actual applicable artifact qualification; unresolved empirical labels separately identified) | FAIL | BLOCKED | STALE. If archive or required artifact missing, do not assert complete evidence; continue admissible independent work then return partial with blocker. No operator follow-up midcampaign for routine shell/env problems; escalate only real authority/semantic/security conflict or irrecoverable prerequisite. Central will adjudicate acceptance, fix actual defects, and derive next issue; no PR or closure.
- Archive path/size/hash, actual inventory seal receipt, retention root, private attachment required, and exact reasons for omitted raw evidence.

Use canonical GHDEV-10 friction block (not just a count). If events:
```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "yes"
  events:
    - scenario: "<short repository/task scenario key>"
      requested_shape: "<bounded sanitized requested command>"
      effective_shape: "<bounded actual command or same-as-requested or unknown>"
      rewrite_provenance: "<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>"
      event_kind: "<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>"
      execution_effect: "<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>"
      correction_or_annotation: "<bounded correction/error/annotation>"
      replacement_shape: "<corrected requested/effective command|none>"
      recipe_reference: "<GHDEV-10 recipe key|none>"
      resource_reference: "<plugin/repo resource|none>"
      contract_conflict: "<yes|no|uncertain>"
      durable_gap_candidate: "<yes|no|uncertain>"
  omitted_sensitive_values: "<yes|no>"
COMMANDS_MATCH_HANDOFF: "<yes|no>"
```
Zero-event unredacted form:
```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```
Record recovered invocation errors, identity misbinding, live guard annotations, requested/effective command divergence, and discovery due to underspecified instructions; do not report harmless compression as a failure. A product regression is a substantive failure, not necessarily command-shape friction. No repeated unsafe attempts or policy bypass. Stop after one consolidated handback.
