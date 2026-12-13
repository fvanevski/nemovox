# #92 B2 — paired source-aware realization qualification

Authority: #90/#92, AGENTS.md, accepted B1 adjudication 7680567895 and #91 nonpromotion 7680039814/7680160476. Preserve B1 accounting fix, accepted main, all original evidence. Central-authored research-only producer, no production route change. Host executes and collects bounded evidence, not architecture or policy development.

## Prospective causal boundary and gates

A = canonical balanced text-only bilingual native proposal + unchanged ordinary findings comparator and guards. B = same, with existing source-only interpretation (up to two materially distinct supported readings; no separate adjudication) and exact realization advisory. No comparison conditioning, alternate comparator, hard-primary preservation, catalogs, pressure, new source correction, or extra evidence acquisition during either scored arm. Both use xhigh 2048/8192 proposal and interpretation, xhigh 1024/8192 comparison, temperature zero. Compare actual proposal and guarded selected allocation separately. Check identical initial proposal wire after removal of B advisory and guidance. Text-only is a controlled stratum, not equivalence to ordinary media-enabled review; existing automatic acquisition unaffected. No acoustic or canonical source-truth claim.

A pre-proposal batch route nominates B if current bound review_source_uncertainty exists or validated connected specialist joint MT differs lexically (case/punctuation/spacing normalized) from constituent primary allocation. The latter is a proxy, not a semantic or homophone verdict. B1 found zero bound uncertainty markers; no claim of B1 coverage. No private audit grades, post-proposal nominations or new challenger disagreement as trigger. Whole atomic groups, unchanged source/MT, disabled review no action, protected force-off/unsupported/incompatible bypass. Forced B on every frozen batch is diagnostic; prospective automatic route uses A on bypass and B only on signal. No actual production activation.

Four authored groups, 16 occurrences/14 whole owners, contextual lexical/actor/negation, genuine ambiguity, protected name/number/idiom and no-signal bypass, answer requirements fixed before calls. Novel natural families 2 zh and 1 ja. Deterministic hash-order choice, retained unreviewed canonical source/MT preferred, otherwise one new original center excerpt <=120s per family, fresh ordinary MOSS and specialist MT once solely to construct common independent baseline inputs, not new acoustic-evidence treatment. No repeat/substitution/resampling after parent freeze. 6–12 timed whole-atomic center window, complete admitted recording context. Retained full-original pre-review contracts <=600 occurrences, complete context required. If fewer eligible novel families exist, complete available natural and authored, natural promotion fails. Preparation max 3 MOSS, 3 primary MT and up to 3 objectively-required existing fallback MT, 1200s per pool, 3600 total, 6–90 events/excerpt. No extra ASR, MT, visual, challenger or model acquisition inside scored arms except owned Qwen review. No source truth promotion. Unsupported acoustic/caption-dependent classes remain deferred with B1 limitations.

## T1 exact candidate and CPU prerequisites

From /workspace/nvidia-transcribe, EXPECTED_HEAD from kickoff:
    OWNER=/workspace/nvidia-transcribe
    RUN=$(mktemp -d /workspace/nemovox-92-b2.XXXXXXXX)
    chmod 700 "$RUN"
    git -C "$OWNER" fetch origin refs/heads/issue/92
    test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$EXPECTED_HEAD"
    git -C "$OWNER" worktree add --detach "$RUN/candidate" "$EXPECTED_HEAD"
    cd "$RUN/candidate"
    export PYTHONPATH="$RUN/candidate/src:$RUN/candidate"
    PY="$OWNER/.venv/bin/python"
    "$PY" -m compileall -q src scripts tests
    "$PY" -m pytest -q tests/test_source_realization_qualification.py tests/test_recording_review.py tests/test_semantic_processing.py tests/test_translation_review.py tests/test_qualify_practical_review.py tests/test_source_uncertainty_diagnosis.py -m 'not gpu'
    git diff --check 753a492a0ce69b117161a8c19ba87e50d6e3ba4d HEAD
Authenticate execution tree/blobs/imports. B1 332 CPU tests accepted scoped; no extra B1 ASR or original job extraction. Trusted Verify final gate for eventual single PR. On semantic failure stop inference and return exact failure; routine mechanical path/command repair allowed, no substantive edits. Preserve actual failure.

## T2 inventory and pre-outcome baseline freeze

A2R archive exact 397725 B SHA f833e0990d7fcedb5050fe552f4a895e9cc1ab48cb610032678ea46cd2f89028; B1 archive 197442 B SHA 4ed48535ff19df0a146fc69974a772ab3711d2b35d0db45fa33cf26627682e7b. Use actual prior accepted archives; if moved locate by exact digest in prior scratch roots. Producer authenticates A2R manifest/all payloads and B1 identity. A2R preparation-plan exposes previous eight parent/family entries and three selected natural parent/family entries; carry exactly those as exclusions (selected entries use A2R archive SHA as evidence_sha256), B1 same original parent. Add any other discovered exposure commitments. Metadata/series-level independence, not universal proof. No reference stream or English translation inspection to choose. Max24 candidates. Per parent proof JSON <=16KiB exact keys parent_media_sha256, family_sha256, language, family_basis, exposure_basis (actual family/language/exposure evidence); distinct series, not derived/reused clips. Select retained unreviewed MT preferentially. If none, new original recordings only, no substitutions after freeze.

Write private "$RUN/inventory.json":
    {"schema":"nemovox-92-b2-realization/v1","scope":"actual bounded host exposure search","exposure_inventory_complete":true,"exposed":[{"parent_media_sha256":"actual","family_sha256":"actual","evidence_sha256":"actual"}],"inputs":[{"input_kind":"fresh","language":"zh","media":"actual original path","parent_media_sha256":"actual","family_sha256":"actual","lineage":"original_recording","lineage_evidence":"private proof path","lineage_evidence_sha256":"actual","audio_stream":0,"reference_exposed":false,"candidate_exposed":false,"reference_conditioned":false}]}
For retained candidate use input_kind retained, contract and contract_sha256, checkpoint and checkpoint_sha256 (actual specialist MT checkpoint), media_sha256 equal original parent, actual translation_review.status disabled; no reference or prior candidate exposure. Do not invent a retained input or rekey anything. Registry actual NEMOVOX_MODEL_RESOURCES or owner configs/model-resources.local.json; no modification/download/external eviction. Selected adapters moss_events/hy_mt3_worker/plamo_worker/ninfer_qwen4. Freeze actual current rolling runtime.

    A2R=/workspace/nemovox-91-a2r.w5SgZC60/issue91-a2r-private-evidence.tar.gz
    B1=/workspace/nemovox-92-b1.BQSifwF5/issue92-b1-private-evidence.tar.gz
    REGISTRY="$OWNER/configs/model-resources.local.json"
If NEMOVOX_MODEL_RESOURCES is set, use its actual value instead of default.
    INV_SHA=$(sha256sum "$RUN/inventory.json" | cut -d' ' -f1)
    "$PY" -m scripts.qualify_source_realization prepare --root "$RUN/candidate" --commit "$EXPECTED_HEAD" --a2r "$A2R" --b1 "$B1" --inventory "$RUN/inventory.json" --inventory-sha256 "$INV_SHA" --registry "$REGISTRY" --output "$RUN/prepared" --confirm-preparation
Preparation freezes parent, source/MT, route, runtime and order, no proposal/comparison calls. Previous A2R preparation implementation reused narrowly before its proposal stage; no #91 guidance or comparator code. If unexpected preparation failure, preserve partial evidence, no replay/substitution. If fewer eligible families at freeze, continue all admitted groups and authored.

Before opening prepared contracts or inspecting primary English, route or arm outputs, assess prepared/source-packet.json only (source-only, actual owner IDs, authored answer requirements). Separate assessor from Qwen4, actual harness/model and language capability, source-relative not human acoustic truth. Freeze supported core, material uncertainty, protected requirements, gradable/ungradable for EVERY owner; key group:colon-joined IDs. Write private "$RUN/source-labels.json":
    {"schema":"nemovox-92-b2-realization/v1","source_packet_sha256":"actual SHA256","before_treatment":true,"assessor":"actual separate model/harness and limitations","owners":{"authored-01:event-00000:event-00001":{"gradable":true,"supported_core":"actual supported propositions","material_uncertainty":"explicit unresolved distinctions","protected":true}}}
All authored owners gradable/protected; adequate rendering may preserve genuine uncertainty. Natural ungradable only if source-relative assessment genuinely unavailable, frozen before treatment. No English reference or answer keys to generation.

## T3 canonical paired execution

    PLAN_SHA=$(sha256sum "$RUN/prepared/plan.json" | cut -d' ' -f1)
    SOURCE_LABEL_SHA=$(sha256sum "$RUN/source-labels.json" | cut -d' ' -f1)
    "$PY" -m scripts.qualify_source_realization run --root "$RUN/candidate" --commit "$EXPECTED_HEAD" --plan "$RUN/prepared/plan.json" --plan-sha256 "$PLAN_SHA" --source-labels "$RUN/source-labels.json" --source-labels-sha256 "$SOURCE_LABEL_SHA" --registry "$REGISTRY" --output "$RUN/scored" --confirm-live
Alternating A/B order. One managed owned session per cell (journal cannot rebind after acquisition). Exact runtime, release, no external services. Max8 physical/cell,64 total; work<=180k/cell,1.8M total; native wall<=360s/cell,1800s total; elapsed3600s, timeout180s. Measured overrun stops; no client length retry, canonical bounded recovery within budget. One positively settled verified native failure may permit only distinct undispatched cells after actual release/clear journal; no replay failed cell. Second verified error or unknown outcome stops. Application invalid cell remains failed; independent cells only after release and clear journal. Exact actual requests, sanitized response content (no raw thought), physical terminal receipts, ordinary comparator policy, full selected/guarded allocation and zero-call continuation. Original evidence, media and source/MT unchanged.

## T4 blinded grading and scoring

If complete or paired subset available, inspect scored/blind.json only before grading, not mapping.json, per-arm results or route. Assess exact primary, both proposals and both selected allocations against frozen preassessment and actual source. adequate = all material supported meaning, legitimate uncertainty preserved; defective = material contradiction/loss/invention/invalid allocation; uncertain = insufficient source-relative evidence; ungradable only prospectively ungradable. Also independently record whether each side's selected allocation contains a material defect absent the other side's allocation (not a fluency preference). Both can be true if different defects; ungradable has neither. Preserve full allocation ownership. Write "$RUN/grades.json":
    {"schema":"nemovox-92-b2-realization/v1","blind_sha256":"actual","assessed_without_mapping":true,"assessor":"actual independent assessor and limitations","owners":{"actual owner key":{"primary":"adequate|defective|uncertain|ungradable","left":{"proposal":"...","selected":"..."},"right":{"proposal":"...","selected":"..."},"left_new_material_defect":false,"right_new_material_defect":false,"basis":"specific bounded source-relative justification including directional defects"}}}
    BLIND_SHA=$(sha256sum "$RUN/scored/blind.json" | cut -d' ' -f1)
    GRADE_SHA=$(sha256sum "$RUN/grades.json" | cut -d' ' -f1)
    "$PY" -m scripts.qualify_source_realization score --plan "$RUN/prepared/plan.json" --plan-sha256 "$PLAN_SHA" --run "$RUN/scored" --blind-sha256 "$BLIND_SHA" --source-labels "$RUN/source-labels.json" --source-labels-sha256 "$SOURCE_LABEL_SHA" --grades "$RUN/grades.json" --grades-sha256 "$GRADE_SHA" --output "$RUN/score.json"
Predeclared screen: all three natural families and complete paired cells; >=2 triggered independent families incl >=1 Mandarin, >=1 gradable owner each; >=1 net defective-to-adequate repair over regressions in triggered natural cohort, or equal grades/zero directional regression with >=20% work reduction and wall<=1.1x. Uncertain-to-adequate is reported separately, not a material repair. ZERO new material defects or deterioration of ordinary adequate selected allocations (including selected proposal to defective/uncertain), zero authored protected failures, no invalid/partial owner admission or source rewrite, actual authored positive and bypass class. Quality gain cost work<=1.5x A and native wall<=2x A, for BOTH triggered class and whole prospective natural route (A on bypass, B on triggered). Equal-quality ratios both class and route. All actual paid A+B cost separate. Forced B all natural diagnostic only; no post-hoc language or fixture exclusion, no grade-dependent eligibility, no reinterpretation of failed gate. Qualifies at most scoped text-only source-relative class; production no-media/unsupported and acquisition interaction, B3/review/delivery separate. Preserve B1 and A1 residuals if no safe improvement; no new comparator prompt campaign.

## T5 seal and publish

    "$PY" -m scripts.qualify_source_realization seal --prepared "$RUN/prepared" --run "$RUN/scored" --source-labels "$RUN/source-labels.json" --grades "$RUN/grades.json" --score "$RUN/score.json" --archive "$RUN/issue92-b2-private-evidence.tar.gz" --public-summary "$RUN/public-summary.json"
If no source labels/score/grades exist, omit respective optional flag. If prepare failed before plan, return bounded available evidence with hashes/receipts/manifest, no fabricated successful summary or retry. Exact allowlisted private packet; no audio, video, weights, raw thought, full checkpoints, credentials or raw native traces. Verify contents. Public aggregates only; privacy screen. Publish one evidence-only commit directly descended from EXPECTED_HEAD on issue/92, exact remote read before non-force push, readback parent/tree/changed paths. Only .handoff/issue-92/evidence/b2/{public-summary.json,validation.json,friction.yaml,manifest.json}. Manifest each other file hash/size + private archive commitment. No PR, merge, deployment, closure or source change.

Evidence matrix:
- B2-1 source/CPU: exact commit/tree/blob and imports, tests commands/exits/counts, actual scope.
- B2-2 frozen inputs/trigger: exposure/lineage, actual parent and resource identities, source/MT/owner geometry, preparation vs reuse, ASR/MT costs and release, prelabels, actual pre-proposal signals. Private bounded source/MT and commitments; public aggregates.
- B2-3 execution/integration: actual canonical wire/sanitized response, native attempts/error/cost, admitted advisory no source truth, proposal/ordinary comparison/postguard allocation, matched initial request parity, unowned unchanged, zero-call replay and release. Preserve native failure/unknown cost, no imputation.
- B2-4 qualification: prelabels, blinded grades/directional basis, whole-owner joins, prospective route vs ordinary and forced B, all paid cost, source/MT preservation, actual gates and residuals.
- B2-5 delivery: archive SHA/size/manifest/member verification, exact public evidence commit and readback, original input preservation, canonical friction.
Return all criteria, exact identities, failures and limitations, archive path/digest and canonical:
    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"
For nonempty events include scenario, actual requested_shape, effective_shape, rewrite_provenance, event_kind, execution_effect, correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate, sensitive omission. No erasing recovered friction. Attach private archive via operator. Stop for Central adjudication; no source edits or further campaigns.
