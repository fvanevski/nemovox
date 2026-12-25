# Issue #156 P5 — Diagnose Narrowed Meanings (S5, Report Only)

Diagnostic audit for [#156 P5](https://github.com/fvanevski/nemovox/issues/156) (parent roadmap [#153](https://github.com/fvanevski/nemovox/issues/153)).

## Measurement Across Retained Reviews
- Scanned `111` retained `translated.contract.json` contracts containing `12,309` corrected English lines (`14,489` comparative assessments).
- Lines where a comparative finding flagged lexical specificity / narrowing / stronger wording with `original == "supported"` and `proposal != "supported"`: **`23 / 12,309` (`0.19%`)**.
- In the baseline audit episode (`286` lines), S5 occurred on **`1 / 286` (`0.35%`)**.

## Disposition: Do Not Change Comparison
Matching the `#149` decision bar (require a recurring class across episodes before altering comparison prompts/schemas), narrowed-meaning replacements at `0.19%` do not reach the frequency threshold to justify modifying comparative review. Comparison prompts and schemas remain unchanged for S5.
