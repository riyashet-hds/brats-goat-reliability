"""Per-group aggregation and the generalization gap.

Turns a list of per-case metric dicts into per-region summaries, and (given cohort
labels) into per-cohort breakdowns + the in-distribution-vs-unseen generalization gap
with a significance test. Following the QU-BraTS paper's recommendation, we keep the
per-case arrays and report distributions + significance, not just means.

Cohort labels plug in here when real cohort metadata is available, or via proxy
distribution-shift splits otherwise.

Run the self-test:  python code/03_evaluation/aggregate.py
"""

from __future__ import annotations

import numpy as np
from scipy.stats import ranksums

REGIONS = ("WT", "TC", "ET")


def _stats(vals):
    vals = np.asarray(vals, float)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return {"n": 0, "mean": np.nan, "median": np.nan, "std": np.nan, "q25": np.nan, "q75": np.nan}
    return {
        "n": int(vals.size), "mean": float(vals.mean()), "median": float(np.median(vals)),
        "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
        "q25": float(np.percentile(vals, 25)), "q75": float(np.percentile(vals, 75)),
    }


def _collect(per_case, region, metric):
    return np.array([c[region][metric] for c in per_case], float)


def aggregate(per_case, group_labels=None, regions=REGIONS):
    """per_case: list of {region: {metric: value}}. Returns overall (+ per-group) stats."""
    metrics = sorted(per_case[0][regions[0]].keys())
    overall = {r: {m: _stats(_collect(per_case, r, m)) for m in metrics} for r in regions}
    out = {"metrics": metrics, "regions": list(regions), "overall": overall, "n_cases": len(per_case)}
    if group_labels is not None:
        labels = np.asarray(group_labels)
        groups = sorted(set(labels.tolist()))
        out["groups"] = groups
        out["per_group"] = {
            r: {m: {g: _stats(_collect(per_case, r, m)[labels == g]) for g in groups} for m in metrics}
            for r in regions
        }
    return out


def generalization_gap(per_case, group_labels, reference, metric="dice", regions=REGIONS):
    """Gap = reference-group mean minus each other group's mean, per region, with a
    Wilcoxon rank-sum (Mann-Whitney) p-value (independent cohorts). Positive gap = the
    model is worse on the unseen group."""
    labels = np.asarray(group_labels)
    groups = [g for g in sorted(set(labels.tolist())) if g != reference]
    rows = {}
    for r in regions:
        vals = _collect(per_case, r, metric)
        ref = vals[labels == reference]
        rows[r] = {}
        for g in groups:
            other = vals[labels == g]
            p = float(ranksums(ref, other).pvalue) if len(ref) and len(other) else np.nan
            rows[r][g] = {
                "ref_mean": float(np.nanmean(ref)) if len(ref) else np.nan,
                "group_mean": float(np.nanmean(other)) if len(other) else np.nan,
                "gap": float(np.nanmean(ref) - np.nanmean(other)) if len(ref) and len(other) else np.nan,
                "p_value": p,
            }
    return {"reference": reference, "metric": metric, "rows": rows}


# --------------------------- self-test ---------------------------
def _selftest():
    rng = np.random.default_rng(0)
    per_case, labels = [], []
    # "in_dist" cases: high dice ~0.85 ; "unseen" cases: lower dice ~0.65
    for grp, mu in (("in_dist", 0.85), ("unseen", 0.65)):
        for _ in range(60):
            per_case.append({r: {"dice": float(np.clip(rng.normal(mu, 0.05), 0, 1))} for r in REGIONS})
            labels.append(grp)

    agg = aggregate(per_case, labels)
    print("overall WT dice mean:", round(agg["overall"]["WT"]["dice"]["mean"], 3),
          "| groups:", agg["groups"])
    print("per-group WT dice mean:",
          {g: round(agg["per_group"]["WT"]["dice"][g]["mean"], 3) for g in agg["groups"]})

    gap = generalization_gap(per_case, labels, reference="in_dist", metric="dice")
    row = gap["rows"]["WT"]["unseen"]
    print(f"WT gap in_dist->unseen: {row['gap']:.3f}  (p={row['p_value']:.2e})")

    ok = (0.15 < row["gap"] < 0.25) and row["p_value"] < 1e-6
    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    _selftest()
