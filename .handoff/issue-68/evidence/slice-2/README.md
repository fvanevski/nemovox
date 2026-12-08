# Issue #68 Slice 2 — Sanitized Evidence Summary

- **Terminal State**: `COMPLETE_FOR_CENTRAL_ADJUDICATION`
- **Executed Commit**: `602c2cc3752d6855260def3329b3381efeac3d75`
- **Executed Tree**: `4e83307f965d642b77cbad2a5b1062407514a11c`
- **Controlling Instructions Blob**: `a4b8ea7eda05558f33e48b01e8c7c28fbaafb66b`
- **Frozen Plan SHA256**: `6e197975c5d3d7586f61c7dcc0376e4774702bb827fc93b37c75e7912c675abe`
- **Runtime Snapshot Identity**: `0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598` (`binary_source_binding=UNVERIFIED`)
- **Private Evidence Archive**: `81298` bytes, SHA256 `22421c30b76023464908cb5d38e605a4dbad2739bcdca9d09d330a2594573a3b`, manifest SHA256 `3cdbba79de118093966bb03474e6bf3ba5f3f52dd0fa3f0d746e41b636fc505d` (retained host-private; attach directly to Central)

## E1–E8 Dispositions
| Criterion | Disposition | Notes |
| --- | --- | --- |
| E1 | PASS | Clean candidate checkout; import isolation, `py_compile`, 9/9 pytest, `git diff --check`, prepare & execute exits all `0`. |
| E2 | PASS | All 6 native system-block/cache-marker interface booleans verified `true` from engine source; operator approval recorded before execution. |
| E3 | PASS | Exact owner mappings frozen pre-execution; independent ground-truth labels absent in Slice 1 inventory (documented). |
| E4 | PASS | 13/13 fresh isolated sessions, 43/43 physical native POSTs `PASS_SCOPED`, `constraint_complete=true`, independently native-log correlated. |
| E5 | PASS | Complete cost receipts and prospective gate evaluations recorded (both B and C fail primary FR practical qualification gates). |
| E6 | PARTIAL | Actual decoded proposals and comparison choices captured privately for Central adjudication; independent ground-truth labels absent and fixed replay does not validate integrated selection/delivery. |
| E7 | PASS | Studio idle, shared lock verified, `selected_journal` absent, port `:8001` free, GPU VRAM restored (`30811` MiB before/after), zero unapproved mutations. |
| E8 | PASS | Canonical friction ledger (`encountered=no`), verified private manifest/archive, sanitized public packet. |

## Key Aggregate Findings
- **Synthetic controls (Session 01)**: 8/8 checks `true` (`short_warm` 2448/2455 cached, `negative` 0 cached, `long_warm` 51040/51047 cached, `marker_B`/`marker_C` exact prompt-count parity `484 == 484` with `477/484` cached on `marker_C`).
- **Primary FR pair (2 reps per arm, A B C / C B A)**:
  - **C vs A**: `888` cached prompt tokens (`444`/rep), **`4.57%`** computed prefill reduction (**FAIL** `< 10%`), **`-0.13%`** request wall reduction (**FAIL** `< 10%`, rep 2 `1.1115x > 1.05x`), `0.9992x` whole-session wall, `0 MiB` peak VRAM delta, B/C prompt-count parity `true`. **Practical gate: FAIL**.
  - **B vs A**: `0` cached prompt tokens, **`-0.02%`** computed prefill reduction (**FAIL** `< 10%`), `12.25%` request wall reduction confounded by `0.9278x` shorter generated output (not cache-caused). **Practical gate: FAIL**.
- **Engineering mixed witness**:
  - Review pair C vs A: `10.38%` computed prefill reduction (`444` cached/rep), `-37.19%` request wall driven by `1.3492x` output tokens.
  - Unchanged modality pair (`disabled` + `vision`): `0` cached tokens; stochastic vision output-length variance (`1.62x` B, `1.96x` C output tokens) dominates wall time.
- **Comparison choice agreement vs A_rep1**: Primary FR pair `8/8` for A_rep2, B_rep1, B_rep2, C_rep1 and `7/8` for C_rep2; engineering cohort `2/2` across all runs.

## Coverage & Gaps
- No offline native tokenizer CLI; `binary_source_binding=UNVERIFIED`.
- No independent source/alternative ground-truth labels in Slice 1 inventory.
- Fixed-input replay only; no whole-job latency, continuation, advisory selection, or rendering qualification.
- No production integration or default promotion performed; Central retains empirical acceptance and adjudication authority.
