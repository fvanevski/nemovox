# Engineering and semantic evidence foundation (#65)
 
This branch is the initial implementation of the foundation for #64. It does not change the accepted semantic selection or model serving policy.

## Deterministic verification

From the candidate checkout with the project CPU interpreter (install Studio extras in the appropriate isolated environment):
```sh
PYTHONPATH=src:. python -m compileall -q src scripts tests
PYTHONPATH=src:. python -m pytest -m "not gpu" -ra
cd web && npm ci && npm test && npm run build
```
Confirm imported package and scripts resolve under the candidate root. The proposed GitHub-hosted workflow runs Python 3.13 plus Studio extras and Node 22 with the committed frontend lockfile. It is not a host/model qualification or self-authenticating control-plane acceptance. Review actual test collection and skips; no fixed historical count requirement.

## Offline comparison replay

Use the existing current-version evaluation driver, with the actual translated contract and native-review-progress/v5 checkpoint from the same run. Preserve original bytes and compute full SHA-256 digests before use. Run in the exact candidate checkout. Choose a new output in an owner-only directory outside Git (mode 0700); the command creates the file exclusively with mode 0600. The contents include private dialogue and model diagnostics; never publish them.

```sh
PYTHONPATH=src:. python -m scripts.evaluate_semantic_review replay-comparisons \
  --contract "$CONTRACT" --contract-sha256 "$CONTRACT_SHA256" \
  --checkpoint "$CHECKPOINT" --checkpoint-sha256 "$CHECKPOINT_SHA256" \
  --output "$PRIVATE_OUTPUT"
```

This first projection reconstructs final-contract-bound comparator decisions using canonical ownership and keyed decision validation; it checks recorded verdicts and exact source/primary/proposal/final selection, including complete atomic allocations. A comparator proposal verdict may still be vetoed in production; the two facts are separate. Rows without final comparison references are explicitly listed and are not evidence that no inference happened. Use the existing audit command for unbound attempts and full request digests. This does not independently validate MT batch receipts, physical cue lineage, native inference runtime provenance or source-relative linguistic truth; those are separate foundation obligations. It does not execute a model, change a checkpoint or grade translation quality.

## Remaining foundation work

- Independently execute and qualify the deterministic workflow and security tests, including all API consumers; separately evaluate aggregate upload/body and downloader redirect/DNS admission boundaries. No storage deletion.
- Extend the projection against actual native translated contracts and MT/render receipts, bind actual owner/attempt identities, validate missing/deferred/failed states, retain original private evidence with manifest and checksums, and add regression coverage for malformed or incomplete contracts.
- Reuse the existing frozen-case driver for future inference experiments, isolate policy replay from new comparative judgments, and define separate independent source-relative assessment records with no reference leakage.
- Recover retained private FR/JA/ZH cases and derive bounded future issue scope from actual failure attribution. Historical cases diagnose; independent novel cases qualify future defaults.
- Document model-specific runtime smoke prerequisites and commands; do not load models/download weights or change services merely to qualify offline replay.

No new scored inference, merge, deployment, deletion or default promotion is authorized by this foundation work.
