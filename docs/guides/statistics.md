# Statistics guide

> **Simulation only.** These statistics compare policies on synthetic patients. A "called" difference is a statement
> about the simulator, not clinical evidence.

`src/oncorl/v2rl/stats/` is the canonical statistics package for new OncoRL experiments (Phase 2 Batch 2,
2026-11-21). It is a **faithful port**, not a redesign. It ports the hash-frozen `scripts/v2rl_bounded_stats.py` and
the patient-cluster helpers of `src/oncorl/v2rl/analysis.py`. Neither file was changed, and the tests compare the
package with both, exactly.

## 1. Current and legacy methods

| | CURRENT (use for new work) | LEGACY (historical re-analysis only) |
|---|---|---|
| matched-toxicity frontier | polyline through the tuned titration rules for κ5, 10, 15, 20 on the same patients (`stats.frontier`) | straight line through the κ10 and κ15 rules only (`stats.legacy`) |
| outside the frontier's DSN range | flagged *unsupported*; `adj` is extrapolated and not interpreted | extrapolated; overstated one reported contrast about fourfold ([errata E1](../research/errata.md#e1-frontier-extrapolation)) |
| bootstrap | hierarchical: patients clustered, seeds paired within a seed family | per report: seeds resampled independently (S5, S7), or paired (S8) |
| second interval | seed-level t: paired, Welch, or one-sample against the rule | none; with five seeds the bootstrap alone was about 20–25% narrower than a seed-level t ([errata E2](../research/errata.md#e2-bootstrap-intervals-narrower-than-seed-level-intervals)) |
| calling rule | a difference only if **both** 95% intervals exclude zero | bootstrap interval only (these reports predate the both-intervals rule) |
| used by | bounded study (S10), audit cohort, structured study (S14) | history (S5), coordinated (S7) and n-step (S8) reports |

Inside the κ10–κ15 DSN range the two frontiers coincide exactly, as long as κ10 and κ15 are adjacent in DSN order.
`stats.legacy.compare_frontiers(panel)` tabulates both for every arm. Every legacy function emits a
`LegacyMethodWarning`, and the legacy module is not exported by the package.

## 2. Public API

```python
from oncorl.v2rl import stats as S

design = S.get_design("bounded_k10")         # or S.StudyDesign(...) / S.StudyDesign.from_file("design.yaml")
panel = S.Panel(episodes[(episodes.source == "report") & (episodes.noise == "clean")], design)
boot = S.bootstrap(panel, 2000)              # seed 20261115 by default
contrasts = S.contrast_table(panel, 2000, boot=boot)
arms = S.arm_table(panel, 2000, boot=boot)
per_seed = S.per_seed_table(panel)
S.call(point, boot_lo, boot_hi, t_lo, t_hi)  # "higher" | "lower" | "no detectable difference"
S.paired_comparisons(pilot_episodes, 2000)   # cluster bootstrap, label_reduction -> two_draw_reduction
```

| module | contents |
|---|---|
| `design` | `StudyDesign` (immutable; validated), built-in designs `bounded_k10`, `audit_cohort_k10` (the same design), `structured_k10` |
| `frontier` | `polyline`, `is_supported` |
| `panel` | `Panel` (aligned patient × seed matrices; validation), warnings |
| `intervals` | `bootstrap`, `seed_t` |
| `calling` | `call`, `excludes_zero`, `intervals_agree` (diagnostic only) |
| `tables` | `contrast_table`, `arm_table`, `per_seed_table` |
| `cluster` | `cluster_boot`, `paired_comparisons`, `POLICY_ALIASES`, `normalize_policy_names` |
| `legacy` | `linear_frontier`, `legacy_adj`, `legacy_extrapolated`, `compare_frontiers` |

**`StudyDesign`** replaces the module globals of the historical script (`ARMS`, `FAMILY`, `CONTRASTS`, `NAMES`,
`RULE`, `TITRATE`). The historical structured report adapted the frozen module by rewriting those globals in memory,
which the new code never does. Fields: `name`, `arms` (label → evaluation group, in random-number order), `families`
(label → seed family), `contrasts` (`(x, y)` pairs reported as x − y; y may be the rule label `D`), `names`, `rule`,
`frontier_rules`, `rule_label`, `kappa` (for `seeds_feasible`), `description`. `with_group_suffix("@last")` gives the
last-checkpoint variant.

## 3. Exact parity with the historical code

| check | result |
|---|---|
| canonical vs `scripts/v2rl_bounded_stats.py` on synthetic panels: 9 cases (bounded, structured, independent families, a missing arm, unequal family seed counts, last checkpoint, out-of-frontier arms, three-rule frontier, two seeds) | identical: panel matrices, metrics, per-seed values, bootstrap, seed-level t, contrast and arm tables |
| random-number consumption | the identical sequence of `integers` calls, the same outputs and the same final generator state |
| `structured_k10` vs the historical `configure_stats` | the same globals, the same tables |
| Batch 0 golden fixtures (`tests/data/golden/statistics.json`) | reproduced |
| audit cohort (`results/v2rl/bounded_k10/audit_cohort/`, in git) | `contrasts.csv`, `arms_clean.csv` and `arms_medium.csv` reproduced **character for character** |
| bounded report (`results/v2rl/bounded_k10/report/`, needs artifacts) | all 4 views' arm and contrast tables, and `per_seed.csv`, character for character |
| structured report (`results/v2rl/structured_critic/online/report/`, needs artifacts) | all 4 views' arm, contrast and per-seed tables, character for character |
| `cluster_boot`, `paired_comparisons` vs `analysis.py` | identical, apart from the alias label |
| stored pilot `paired_comparisons.csv` (needs artifacts) | **not exactly reproducible** (errata N1). The canonical table adds 8 `fixed_55` rows that the older code lacked. In 10 of the 352 overlapping cells the last printed digit differs (by at most 1×10⁻⁵): the stored table was computed before `episodes.csv` was written at 6 significant digits |
| every stored contrast call in `results/` (327 rows) | equal to the canonical rule; no row has the two intervals excluding zero in opposite directions |

## 4. The calling rule and its known property

A contrast is called "higher" or "lower" only if both the bootstrap and the seed-level t interval exclude zero.
NaN bounds never exclude zero. The direction comes from the sign of the bootstrap point estimate. The historical
rule **does not check that the two intervals agree in direction**. If they exclude zero on opposite sides, the
contrast is still called, in the direction of the point estimate. The canonical rule keeps this exactly, because
changing it would change how results are called. `intervals_agree()` reports the situation as a diagnostic. None of
the stored historical results is affected (§3). Changing the rule needs an explicit decision.

## 5. Input validation and edge cases

Wherever the historical code produced numbers, the canonical code produces the same numbers. Validation only rejects
inputs that the historical code also failed on, or that it turned into undefined values. The two exceptions are
marked †.

| input | historical module | canonical |
|---|---|---|
| a design arm without rows | skipped silently | skipped, with a `MissingArmWarning`; its contrasts are skipped. The CLI fails unless `--allow-missing-arms` |
| comparator rule missing | empty panel, NaN results | `PanelError` |
| frontier rule missing a patient | `ValueError` | `PanelError` (same message) |
| duplicate patient × ANC (× seed) rows | `ValueError` (arms) or a pandas error (rules) | `PanelError` naming the arm or rule |
| missing patient × seed cell | `ValueError` | `PanelError` |
| family arms with different seeds | bootstrap pairs by position if the counts match, otherwise independent draws; paired t on seed labels (NaN if unmatched) | identical numbers, with a `SeedPairingWarning` |
| fewer than two seeds | NaN t interval, NumPy warnings | identical NaN, with a `SeedSampleWarning`; never called |
| no seed-to-seed variation | zero or rounding-level t width | identical, with a `SeedSampleWarning` |
| NaN, infinite, negative or non-numeric DSN or tumour control | NaN DSN accepted, then `RuntimeError("unreachable")`; other cases undefined | `PanelError` |
| arm DSN outside the frontier range | extrapolated `adj`, `supported = False` | identical |
| all frontier rules at one DSN (degenerate frontier) | non-finite `adj` | identical (not repaired) |
| † rows from several sources or noise levels | pooled silently if the patient keys are disjoint | `PanelError`: filter first |
| † arm or rule rows outside the comparator rule's patient set | dropped silently | `PanelError` (invalid cohort assignment) |

None of the checks fires on any historical panel (§3).

## 6. Command line

```bash
python -m oncorl.v2rl.stats designs                       # list built-in designs
python -m oncorl.v2rl.stats designs structured_k10        # print one as JSON (a template for --design-file)

python -m oncorl.v2rl.stats contrasts --episodes results/v2rl/bounded_k10/audit_cohort/episodes.csv \
    --design audit_cohort_k10 --noise clean --out <scratch>/audit_clean --float-format %.5g

python -m oncorl.v2rl.stats contrasts --episodes <eval>/episodes.csv --design-file my_design.yaml \
    --source report --noise clean --checkpoint last --n-boot 2000 --seed 20261115 --out <scratch>/run

python -m oncorl.v2rl.stats paired --episodes results/v2rl/pilot/eval/episodes.csv --out <scratch>/pilot
```

- `--out` is required. Existing files are never overwritten (exit 1), and directories inside `results/` are refused
  (exit 1). Invalid input, design or provenance exit 2.
- Provenance (`oncorl.provenance`) is recorded in `stats_metadata.json`. If it cannot be collected, nothing is
  computed; `--no-provenance` skips it.
- Full float precision by default. `--float-format %.5g` matches the historical report files.

**Output schemas.**

| file | columns / fields |
|---|---|
| `contrasts.csv` | contrast, metric (tc, dsn, adj), point, boot_lo, boot_hi, t_point, t_lo, t_hi, t_df, t_kind, boot_excludes_0, t_excludes_0, called (as the historical `contrast_table`) |
| `arms.csv` | arm, name, supported, tc, tc_lo, tc_hi, dsn, dsn_lo, dsn_hi, adj, adj_lo, adj_hi, seeds, seeds_feasible, seed_sd_adj (as `arm_table`) |
| `per_seed.csv` | seed, tc, dsn, adj, supported, arm (as the reports' `per_seed*.csv`) |
| `paired_comparisons.csv` | A, B, noise, n, delta_tumour_control, dtc_ci_lo, dtc_ci_hi, delta_dsn_days, ddsn_ci_lo, ddsn_ci_hi, delta_cum_dose (as `analysis.paired_comparisons`) |
| `stats_metadata.json` | schema `oncorl.v2rl.stats-run/1`, command, method, design, filters, n_boot, seed, input (file, SHA-256, bytes), panel (patients, rows, arms present, seeds, missing and unsupported arms), warnings, outputs (SHA-256, bytes), provenance, created_utc |

## 7. `analysis.py` is superseded (documentation note)

`src/oncorl/v2rl/analysis.py` is kept unchanged, because `scripts/v2rl_evaluate.py` and `scripts/v2rl_pilot_figures.py`
import it. It still lists the renamed baseline as `label_reduction` and therefore drops `two_draw_reduction` from
current tables ([errata N1](../research/errata.md#n1-renamed-baseline-and-analysis-code-drift)). Use
`oncorl.v2rl.stats.cluster` for new work. A test pins `analysis.py` by its SHA-256.

## 8. Limitations

- Not ported: the structured report's interaction contrast `(C2 − C1) − (A2 − A1)`, the supplement's subgroup and
  secondary-toxicity tables, and the older reports' own bootstraps. They stay in their scripts.
- The design comes from built-in names or a file. A machine-readable study registry (`studies.yaml`) is a later batch.
- The calling-rule property in §4 is preserved, not fixed.
- A degenerate frontier gives non-finite values, as historically. The historical supplement labelled such rows
  "undefined (degenerate frontier)".
