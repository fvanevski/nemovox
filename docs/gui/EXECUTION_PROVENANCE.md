# Job-bound execution provenance

NemoVox records observational attribution alongside existing semantic receipts
during ordinary CLI and Studio operation. It does not require a special audit
switch, another model, new inference, or Git in an installed deployment.

- The per-process observation records the available Git commit/tree, tracked
  dirty state, bounded installed top-level Python source inventory and
  package/tree comparison. A separately captured callable subset compares
  actual loaded code objects with the corresponding observed source. This is
  **not** a complete loaded-source or cryptographic attestation. A moved
  checkout, changed named callable, different child package, absent Git or
  unavailable source is recorded explicitly; a PID or clean Git status alone
  never establishes loaded source. Native model/worker identities remain in
  existing resource and decision receipts.
- Studio records job admission and each actual CLI launch, with exact
  normalized job-request and command digest, child launch identifier and
  observed PID. CLI captures its actual entrypoint, supplied argument digest
  and parser-normalized request digest. Stage producers also record effective
  configuration commitments where useful, without publishing paths, raw
  requests, secrets or provider content. Studio joins its launch evidence to
  actual child receipts and reports source mismatch separately from launch
  identity. Imported recording bytes and offline selected-English copies
  are attributed as copies, not new inference. Actual consumed external
  recording bytes are also compared with the Studio-owned archival copy.
- Each output directory has an optional root marker and a bounded, private,
  atomic JSON provenance manifest. Versioned producer records are addressed by
  their SHA-256; artifact receipts bind the directory identity, logical kind,
  file content digest and producer reference. Inputs refer to exact prior
  artifact receipts and their content commitments when available; same-root
  prior records and producer summaries are resolvable through bounded lineage.
  The exact admitted input digest is preserved even when later readback is
  missing or mismatched. A content receipt is not proof of the last physical
  writer if identical bytes were rewritten without a new attribution record. This does
  not replace the native recording, MT, review, physical-delivery or
  unknown-attempt gates. Missing/mismatched attribution is diagnostic and
  does not make otherwise valid subtitle generation unusable.
- MOSS and specialist MT fingerprint their actual adapter code. To preserve
  compatible checkpoints, the canonical CLI/pipeline records their producing
  boundaries without changing those adapter bytes. A changed checkpoint
  is bound at stage exit (including a Python exception), with the observed
  preimage when continuation was requested. That is an aggregate checkpoint
  writer attribution; it does not assign the new producer to every retained
  request. Unchanged checkpoints are not relabeled. Existing native validators
  alone decide actual reuse. Abrupt termination between stage writes and
  attribution may leave missing or mismatched attribution. Historical inputs
  are not stamped retroactively.
- Rendering records current renderer identity separately from selected
  contract identity. Studio's offline child retains a reference to the
  original parent producer when it can be resolved, preserves the parent and
  selected English bytes, and records actual child outputs. Export observes
  existing authenticated copy receipts and joins to their exact job sources;
  this is not a new live verification of the external destination. Remote
  media is not rehashed for attribution.
- For terminal Studio jobs, GET /api/jobs/{job_id}/provenance provides a
  bounded, read-only, privacy-screened projection. Existing artifact download
  routes do not expose private manifests/checkpoints. The read-only
  evaluate_semantic_review audit and replay-comparisons routes expose recorded
  provenance separately from current replay evidence. Old jobs remain
  readable and report missing historical attribution.
- Scope: ordinary local cooperative writers and accidental mismatch detection.
  Hashes do not defend against an attacker who can replace all data and
  metadata consistently. Attribution reads refuse unsafe/symlinked,
  oversized or unstable inputs. No user data, raw paths, secrets or dialogue
  should be copied into public evidence. Existing privacy and resource
  ownership requirements apply.

## Qualification

Run the repository CPU/Studio tests and the unchanged deterministic Verify
workflow. The issue-99 ordinary/retained-input test invokes the real CLI
subprocess via Studio using an imported synthetic English recording,
translator/review/source acquisition off, then a separate offline child and
export. It checks exact original preservation, launch/source joins,
inference-free controls, privacy, and distinct invocations. Synthetic
checkpoint tests check no-op/changed/fresh continuation, historic absence,
detachment, tampering, dirty/untracked or moved source and installed identity.
Record wall time per capture/write and two-job elapsed time, total manifest
and marker bytes per artifact/job, exact host/interpreter identities and
limitations. These are measurements, not a claim of unmeasured savings.
No full media or native-model campaign is required just to add a stamp.
