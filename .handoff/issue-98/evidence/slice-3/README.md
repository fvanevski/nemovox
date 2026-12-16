# Issue 98 B3 Continuation — Sanitized Public Evidence (Slice 3)

- **Producing candidate commit**: `080596038184737e09925155a83c601fb6a8b101`
- **Producing candidate tree**: `418b581c557364977e6d53da644e31cbd1792725`
- **Staged instruction blob**: `c101a55e76de727351514ff176097e8dd0bf3e9f` (`.handoff/issue-98/slice-3.md`)
- **Accepted main**: `37493b3abc88fbe903404e148802a6dc86096f5d`
- **Prior B3 evidence archive**: SHA256 `9b54820f4a9a7dce8d1aa2df2d9eafbce9e26415318f22dff18580e378ede8fd` (manifest `5bd984e973c2545ceda62605b4b017e1e33748ce6a1f1cc32b4bb87da1a4b256`, producing commit `5f71fc7ffced66634e180f8d8ab0460c590f9607`, reused offline without replay)
- **New continuation private evidence archive**: SHA256 `10b05be41ff65523d2bf275955ecbd3ed9a0d10b9deff0b92e3d08ad6f37944c` (manifest `72e39021185db43b335a52bafc3d4e3700b4bb3af37c3b6598503964945dfc65`, 3,394,145 bytes, 151 normalized mode-0600 regular files)
- **Registry SHA256**: `16ed15f793c44070459ba8bd9afa07fd5ca0cfba49115585d8e268b7642eff30`
- **Admitted runtime identity**: `c7249eb977fd92c92365dd0421b662df0004d4b73894692e2fa8c14dd8534913` (exact match with prior B3)

## Summary of Results

- **T1 Verification**: `tests/test_issue98_continuation.py` passed (`5 passed`), `compileall` passed, worktree import isolation verified, `git diff --check` clean, offline `prior_evidence()` admission passed. Only driver, tests, and continuation docs/instructions changed since `cca437702c9279a4a01b1f6db6db2d111093b9c2`.
- **T2 Novel Cohort**: 0 newly completed Studio jobs (57 unchanged). Two bounded 90s novel natural clips prepared via canonical CLI (`--source-quality off --translation-review off --review-evidence off --ass-layout auto`) from distinct non-exposed families:
  - **Novel Case 1 (`caption_empty`, `ja`)**: 0/30 local caption-band frames; gate activated in B and D.
  - **Novel Case 2 (`caption_positive`, `zh`)**: 9/30 local caption-band frames; burned-in dialogue caption observed and protected (`gate_activated=false` in B and D, `changed=1`).
- **T3 Campaign Execution**: 15/15 new native attempts settled (`4` visual, `123,145` known work tokens, `0` errors, `0` unknown work, `134.24s` elapsed). Cumulative with carried-forward prior B3 (`5` attempts, `1` visual, `69,330` known work, `1` prior verified error / `76,971` unknown reservation): `20/40` attempts, `5/8` visual, `269,446/900,000` work budget charged, `185.21/3600s` elapsed.
- **Affected Matched-Pair Aggregate (Exposed Case 1 + Novel Case 1)**:
  - `2` activated settled allocations (`1` genuinely novel family)
  - `93,187` vs `63,044` known work tokens (`30,143` avoided, **32.35%** reduction, `2` avoided supplements, `0` unknown affected A/B work)
  - Exact A/B selected English and dual-format (`.ass`/`.srt`) delivery equality on both novel cases.
  - Novel Case 1 C (`reasoning_only`) settled (`7,260` tokens, `0` errors).
- **Remaining Blockers**: Independent blinded adjudication by Central on the private blind packet (`grade_status: pending_central_independent_adjudication`), trusted exact-head GitHub Actions Verify run (`no runs found`), capability guidance remains empirically unqualified (no acoustic nomination contrast observed). No promotion, PR, merge, deploy, or closure performed.
