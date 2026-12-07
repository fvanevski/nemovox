# Issue #62 Phase A: host admission and synthetic native-protocol probes

Research-only. Control main 0ce7b9090ab4982a17c530f9eaae772b4bba3be7 / tree d6a614ab571eb31b033b98c34e86e1eddb29cbf8. Read issue #62 and AGENTS.md. This staged package frontloads only host-independent admission/probe logic; the reusable scored evaluation harness and any production transport are subsequent Central work after actual host evidence. No production changes. No scored specimens, actual subtitle generation, NInfer comparison run, model download, install or upgrade. No PR or push by the local agent.

## Authority and host preparation

Build primary (ordinary host execution, no typed assessment needed). Preserve both owner checkouts, live production and shared agent services. Use the exact candidate detached worktree supplied by kickoff. Verify candidate imports for nvidia_transcribe, translation_review, review_execution, review_evidence and scripts.qualify_basalt_protocol. Set PYTHONPATH="$PWD/src:$PWD" from candidate. Existing owner .venv/bin/python is the orchestration interpreter, not the Basalt engine interpreter. Run:
    "$PY" -m compileall -q scripts/qualify_basalt_protocol.py tests/test_basalt_protocol_probe.py
    "$PY" -m pytest -q -ra tests/test_basalt_protocol_probe.py
    git diff --check "$BASE" HEAD
Retain original logs and producer statuses. Do not modify candidate to pass. These are focused Phase A checks; the production tree is unchanged.

Inventory before GPU execution, and retain exact original evidence privately:
- Actual Basalt checkout ref/tree/status, upstream origin, tracked changes, installed launcher and engine/vision/helper executable paths, hashes, modes, sizes, interpreter/venv and package versions. Authenticate local build provenance where possible; otherwise UNVERIFIED, not a fabricated build binding. Do not rebuild or checkout a new revision.
- Local pack actual canonical path, regular-file size, one full SHA256, immutable stat before/after, available metadata/sections (actual installed read-only inspection route), quantization/drafter/vision/tokenizer/template, model provenance/license record. Do not download or convert. Do not assume same pack as upstream benchmarks. Use native read-only help/source for genuinely host-specific inspection, not to rediscover known repo commands. Record any unsupported/unknown facts.
- Authenticate actual deployed NemoVox main/import/runtime configuration and selected NInfer engine/config/checkpoint identity with existing receipts and current observed bytes as needed; no NInfer inference. Preserve operator-maintained runtime and service state. Identify actual Studio CLI launch/environment and effective common NEMOVOX_LIFECYCLE_LOCK, normally ~/.local/state/nemovox/model-lifecycle.lock. Verify pre-existing regular owner-private lock and absent selected journal; no production orphan cleanup. Do not use a separate fake lease. Identify existing active jobs; wait only within reasonable current-job boundary; do not cancel.
- Record GPU driver, device/SM, nvidia-smi memory/process inventory, host RAM, available disk and current unrelated relevant service PID/start/health. Require single RTX 5090, actual at least 27000 MiB free for initial test (control's conservative minimum, not measured Basalt minimum), enough RAM and scratch. Keep capacity policy conservative; no unrelated evictions. Record a capacity blocker rather than weaken it. Existing B4-D8 direct PLE retained. No RAM PLE or KV grid.
- Authenticate actual Basalt launch route. Pinned documented invocation from /workspace/basalt is bin/basalt serve --config PATH with existing Basalt venv active. Actual installation can differ: inspect relevant launcher and venv/binary behavior before GPU work. Script uses PATH with the actual venv bin first, isolated HOME/XDG_CACHE_HOME/CONFIG_HOME/STATE_HOME/TMPDIR and offline env, permitted CUDA library settings, no inherited secrets/proxy. If required launch environment cannot be represented without source change, return BLOCKED with precise evidence. Confirm grammar flag, config shape/version and loopback health/metrics/status routes against actual installed source. Collector requires /health status 200, service=basalt, model=chat, loaded=true, loading=false, max_context=262144, images=true; no generation before positive loaded identity. If actual installed runtime exposes a different readiness schema or lazy loading, return the exact source/response as BLOCKED rather than spoofing the pinned health contract or introducing an unapproved warmup generation. No arbitrary new launch architecture.
- Check port 18081 free; use another verified unused port >=1024 excluding 8001/8002/8005 if necessary. No external listener, no shared endpoint adoption. Record choice. Verify effective config not merely input JSON. The checked template is derived from supplied B4-D8 config, with public model placeholder and no private path. Script materializes actual private config from exact existing pack path; compare all fields to reference. No edits to existing config. Do not enable fit-max-tokens for ordinary probes. Its semantics may be assessed from source; extra live fit tests only on later explicit bounded release.
- Before starting, inspect all staged code and verify actual source API accounting/stop mapping. Pinned Basalt Messages input_tokens excludes cache_read_input_tokens, both wire APIs may map cancel/error to ordinary stop/end_turn, and native thinking tokens may not be exported. Do not claim equivalence from a wire stop alone. Read actual local serve/frontend.py, serve/service.py, serve/api/anthropic.py, serve/api/openai.py, serve/api/structured.py, relevant actual logging/metrics implementation. Return exact excerpts/hashes and native telemetry semantics.

## Run the Central-authored probe collector

Once inventory and focused CPU checks are admitted, use from the exact candidate root (agent binds absolute host-discovered values):

    "$PY" -m scripts.qualify_basalt_protocol \
      --basalt-root /workspace/basalt \
      --basalt-python "$BASALT_PY" \
      --pack "$PACK" \
      --lock "$LIVE_LOCK" \
      --port "$PORT" \
      --output "$SCRATCH/protocol"

SCRATCH must be a new owner-private absolute mktemp root, protocol subdirectory must not exist. Use a long-running foreground command with adequate harness timeout for 30-minute bounded unit runtime plus cleanup; capture actual producer exit separately; do not background and lose supervision. No second generation attempt on ambiguous timeout. Code uses actual production lock inode nonblocking, refuses a production journal, holds lease through private owned transient-unit release. Separate journal specifically avoids production recovery's fixed port 8001. On ordinary error/cancellation finally performs scoped release. If release fails, keep journal, exact unit identity and raw logs; inspect actual unit invocation/cgroup/argv and process identities. Do not stop unproved units, clear journals, or force re-run. RuntimeMaxSec limits interrupted acquisition; report residual unit/port/GPU state if not verified released. No extra run just for a failed response. If interrupted before any generation and positively proven no mutation/inference effect, routine mechanical correction and one safe reattempt in new private output root allowed. Preserve original evidence. No source edits or unsupported parser changes.

The collector stages 10 distinct probes per wire route, 20 total, sequentially in one Basalt acquisition. Both are prospectively declared; not silent fallback. Actual schema shapes: proposal with native advisory/evidence anyOf; keyed comparator; interpretation; adjudication; inline synthetic PNG with actual visual schema; small enum grammar; answer-room boundary; extended comparator; forced-length and context rejection. All use synthetic text/graphics, no natural scoring. For output exhaustion, deliberately ask for an enum string far larger than 256 tokens with thinking disabled. Context-overflow uses cap 262144; with fitting disabled expect explicit 400 context rejection. Reserve requests budget 2048 under cap 512. Collect actual source/log clamp, thinking closure, answer completion; missing counters NOT_ASSESSED. A valid response alone does not prove clamp or grammar enforcement. Record all failures, no retry, no favorable resampling. One run, at most 20 generation POSTs; cap across non-overflow requests 122,368 tokens (two times 61,184; overflow cases must be rejected before generation); 180s HTTP timeout per request, 300s startup, 1800s owned unit runtime. Deadline expiration is evidence, not reason to relax it. On transport failure stop, do not replay unknown work. If neither transport meets contract, return evidence and nonpromotion/blocker recommendation; don't implement repair.

Read original request/HTTP/response/assessment and metrics files, engine/server logs and status. Correlate request ID, original actual start/finish, effective reasoning/closure, usage/cache accounting, native terminal events, actual DFlash2 and vision ownership. Collect request-level timing, PLE/cache telemetry, speculation counters if exported, owned GPU sample/release, host RAM/I/O observations. The collector snapshots actual owned cgroup members, executable, PID/start ticks, argv digests and private path permissions at readiness and after each probe; use these original receipts plus native logs and source evidence. Capture actual engine/vision child executable hashes from authenticated installed files. A transient child absent at a snapshot is NOT_CAPTURED, not proof it did not run. Do not manufacture mid-flight evidence after release. Native status/log association absent => NOT_CAPTURED/NOT_ASSESSED; successful JSON not proof. The collector reports WIRE_AND_FIXTURE_VALID, not PASS; Central adjudicates terminal/receipt adequacy. Assess observed two-color synthetic visual response as a bounded sanity check, not semantic competence. Review raw synthetic stop/truncation/context receipts; a failed semantic fixture may coexist with transport support. Test no live inference after owned release. Confirm common lock free, journal absent, listener gone, cgroup empty, observed GPU contexts absent, actual RAM/cache state restored or explicitly accounted, no new public/shared logs. Compare owner source/status, protected production config/unit identities and unrelated service state before/after. No source write, remote write, model download, restart or other deployment.

## Required evidence and delivery

Use one private archive outside evidence input tree. R1 source/authentication (exact candidate Git/tree/import proofs, original compile/diff/pytest logs and rc, both owner before/after); R2 host/asset/runtime (actual pack/binary/venv/config/launch, license/provenance, source contract excerpts, host resource and unrelated-service baselines); R3 original protocol request/response/HTTP and per-case assessments for all attempted probes, raw synthetic payloads permitted, native usage/metrics and log correlation incl failed/unknown/not-executed cases; R4 actual lifecycle, lease, process/cgroup/listener, GPU/host RAM release, privacy/cache/trace and nonowned preservation; R5 criterion matrix, proposed transport choice with limitations, budget/effort and accounting semantics, schema/vision support, every unmet gate and recommendation; R6 original evidence manifest, SHA256SUMS and friction. Capture actual producer rc for collector. Screen raw logs for unrelated private dialogue, keys, user data or reversible token traces; exclude sensitive originals from transfer, preserve privately by path/digest and identify missing evidence. Do not transfer model packs, binary blobs, venv, full process env, owner private files or unrelated agent logs. Only synthetic requests and corresponding scoped synthetic native responses are intended for transfer. Retain raw original private logs and screened relevant excerpts. For each archived member include path, bytes, sha256; noncircular checksums; verify safe regular members, no absolute paths, traversal, duplicate paths, symlinks. Archive mode 0600. Preserve original run and private scratch until Central acceptance. No GitHub publication of host evidence. No local commits or push. Attach archive to Central in next message; include outer SHA-256, byte count, manifest/member inventory.

Return Phase A dispositions: SOURCE_IDENTITY, HOST_ADMISSION, BASALT_ARTIFACT_IDENTITY, CONFIG_ADMISSION, FOCUSED_CPU_VERIFY, MESSAGES_PROTOCOL, CHAT_PROTOCOL, EFFECTIVE_BUDGET, NATIVE_TERMINAL_EVIDENCE, VISION, RESOURCE_RELEASE, PRIVACY, PRESERVATION, EVIDENCE_DELIVERY as PASS/FAIL/BLOCKED/NOT_ASSESSED where appropriate; distinguish probe result from promotion. FINAL=COLLECTED_FOR_CENTRAL|BLOCKED|FAIL|STALE. Report actual requests attempted and each status, total elapsed, actual runtime/source identity, exact archive fields and limitations. No scored evaluation or production adapter; STOP after evidence delivery.

EVIDENCE_PACKET_REQUIRED=yes
GITHUB_EVIDENCE_ROOT=none
GITHUB_EVIDENCE_COMMIT=none
EVIDENCE_ARCHIVE_REQUIRED=yes
PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE=yes
PRIVATE_ARCHIVE_UPLOAD_REQUIRED=yes
CENTRAL_REVIEW_ATTACHMENT_REQUIRED=yes
EVIDENCE_REQUIRED_ARTIFACTS=R1-R6
EVIDENCE_INCLUDED_ARTIFACTS=<actual>
EVIDENCE_MISSING_ARTIFACTS=<actual>
EVIDENCE_PRIVACY_CHECK=<actual>
EVIDENCE_INTEGRITY_CHECK=<actual>
EVIDENCE_ARCHIVE_STATUS=READY|BLOCKED
EVIDENCE_ARCHIVE_PATH=<actual>
EVIDENCE_ARCHIVE_SHA256=<actual>
EVIDENCE_ARCHIVE_BYTES=<actual>
EVIDENCE_MANIFEST=<actual>
TESTED_SOURCE_SHA=<exact>

COMMAND_SHAPE_FRICTION:
  encountered: "yes"
  events:
    - scenario:
      requested_shape:
      effective_shape:
      rewrite_provenance:
      event_kind:
      execution_effect:
      correction_or_annotation:
      replacement_shape:
      recipe_reference:
      resource_reference:
      contract_conflict:
      durable_gap_candidate:
  omitted_sensitive_values: "yes|no"
COMMANDS_MATCH_HANDOFF: "yes|no"

If no friction:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
