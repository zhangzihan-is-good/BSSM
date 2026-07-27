from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import normalized_mutual_info_score


def _holm_adjust(p_values: Sequence[float]) -> List[float]:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    total = len(values)
    for rank, index in enumerate(order):
        candidate = (total - rank) * values[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def _bootstrap_mean_ci(
    differences: np.ndarray,
    seed: int,
    iterations: int = 10000,
) -> Tuple[float, float]:
    generator = np.random.default_rng(seed)
    draws = generator.choice(
        differences,
        size=(iterations, len(differences)),
        replace=True,
    ).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def paired_comparison(
    reference: pd.DataFrame,
    comparator: pd.DataFrame,
    metric: str,
    seed: int,
) -> Dict[str, object]:
    keys = ["dataset", "protocol", "subject"]
    left = reference.groupby(keys, as_index=False)[metric].mean()
    right = comparator.groupby(keys, as_index=False)[metric].mean()
    paired = left.merge(right, on=keys, suffixes=("_reference", "_comparator"))
    if len(paired) < 3:
        return {
            "n_subjects": len(paired),
            "status": "insufficient_subject_pairs",
            "metric": metric,
        }
    difference = (
        paired["%s_reference" % metric] - paired["%s_comparator" % metric]
    ).to_numpy(dtype=float)
    if np.allclose(difference, 0):
        wilcoxon_stat, wilcoxon_p = 0.0, 1.0
    else:
        wilcoxon_stat, wilcoxon_p = stats.wilcoxon(
            difference,
            alternative="two-sided",
            zero_method="wilcox",
        )
    mean = float(np.mean(difference))
    std = float(np.std(difference, ddof=1))
    if std == 0.0:
        t_stat = float("inf") if mean != 0.0 else 0.0
        t_p = 0.0 if mean != 0.0 else 1.0
    else:
        t_stat, t_p = stats.ttest_rel(
            paired["%s_reference" % metric],
            paired["%s_comparator" % metric],
        )
    dz = mean / std if std > 0 else float("nan")
    nonzero = difference[difference != 0]
    if len(nonzero):
        ranks = stats.rankdata(np.abs(nonzero), method="average")
        positive_rank_sum = float(ranks[nonzero > 0].sum())
        negative_rank_sum = float(ranks[nonzero < 0].sum())
        rank_biserial = (
            (positive_rank_sum - negative_rank_sum)
            / (positive_rank_sum + negative_rank_sum)
        )
    else:
        rank_biserial = 0.0
    ci_low, ci_high = _bootstrap_mean_ci(difference, seed)
    shapiro_p = (
        float(stats.shapiro(difference).pvalue)
        if 3 <= len(difference) <= 5000 and np.ptp(difference) > 0
        else float("nan")
    )
    return {
        "status": "ok",
        "metric": metric,
        "n_subjects": len(paired),
        "reference_mean": float(
            paired["%s_reference" % metric].mean()
        ),
        "comparator_mean": float(
            paired["%s_comparator" % metric].mean()
        ),
        "mean_paired_difference": mean,
        "median_paired_difference": float(np.median(difference)),
        "bootstrap_95ci_low": ci_low,
        "bootstrap_95ci_high": ci_high,
        "wilcoxon_statistic": float(wilcoxon_stat),
        "wilcoxon_p": float(wilcoxon_p),
        "paired_t_statistic": float(t_stat),
        "paired_t_p": float(t_p),
        "cohen_dz": dz,
        "matched_pairs_rank_biserial": rank_biserial,
        "shapiro_difference_p": shapiro_p,
    }


def sd_si_difference_in_differences(
    frame: pd.DataFrame,
    reference_name: str,
    comparator_name: str,
    metric: str,
    seed: int,
) -> List[Dict[str, object]]:
    subset = frame[
        frame["model"].isin([reference_name, comparator_name])
        & frame["protocol"].isin(["sd10", "si"])
    ]
    averaged = subset.groupby(
        ["dataset", "subject", "model", "protocol"],
        as_index=False,
    )[metric].mean()
    rows: List[Dict[str, object]] = []
    for dataset, dataset_frame in averaged.groupby("dataset"):
        pivot = dataset_frame.pivot_table(
            index="subject",
            columns=["model", "protocol"],
            values=metric,
        )
        required = [
            (reference_name, "sd10"),
            (reference_name, "si"),
            (comparator_name, "sd10"),
            (comparator_name, "si"),
        ]
        if any(column not in pivot.columns for column in required):
            continue
        complete = pivot.dropna(subset=required)
        reference_gap = (
            complete[(reference_name, "sd10")]
            - complete[(reference_name, "si")]
        )
        comparator_gap = (
            complete[(comparator_name, "sd10")]
            - complete[(comparator_name, "si")]
        )
        reference = pd.DataFrame(
            {
                "dataset": dataset,
                "protocol": "sd_si_gap",
                "subject": complete.index,
                metric: reference_gap.to_numpy(),
            }
        )
        comparator = pd.DataFrame(
            {
                "dataset": dataset,
                "protocol": "sd_si_gap",
                "subject": complete.index,
                metric: comparator_gap.to_numpy(),
            }
        )
        result = paired_comparison(reference, comparator, metric, seed)
        result.update(
            {
                "dataset": dataset,
                "reference_model": reference_name,
                "comparator_model": comparator_name,
                "estimand": "(reference_SD-reference_SI)-(comparator_SD-comparator_SI)",
            }
        )
        rows.append(result)
    return rows


def run_statistics(
    metrics_path: str,
    reference_name: str,
    output_dir: str,
    seed: int = 0,
) -> pd.DataFrame:
    frame = pd.read_csv(metrics_path)
    required = {
        "model",
        "dataset",
        "protocol",
        "subject",
        "seed",
        "accuracy",
        "macro_f1",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("Metrics file is missing columns: %s" % sorted(missing))
    if reference_name not in set(frame["model"]):
        raise ValueError("Reference model %r is absent" % reference_name)
    reference = frame[frame["model"] == reference_name]
    rows: List[Dict[str, object]] = []
    for dataset in sorted(frame["dataset"].unique()):
        for protocol in sorted(frame["protocol"].unique()):
            subset = frame[
                (frame["dataset"] == dataset)
                & (frame["protocol"] == protocol)
            ]
            reference_subset = subset[subset["model"] == reference_name]
            if reference_subset.empty:
                continue
            for comparator_name in sorted(set(subset["model"]) - {reference_name}):
                comparator = subset[subset["model"] == comparator_name]
                for metric in ("accuracy", "macro_f1"):
                    result = paired_comparison(
                        reference_subset,
                        comparator,
                        metric,
                        seed,
                    )
                    result.update(
                        {
                            "dataset": dataset,
                            "protocol": protocol,
                            "reference_model": reference_name,
                            "comparator_model": comparator_name,
                        }
                    )
                    rows.append(result)
    result_frame = pd.DataFrame(rows)
    valid = result_frame["status"] == "ok" if not result_frame.empty else []
    if len(result_frame) and np.any(valid):
        result_frame.loc[valid, "wilcoxon_p_holm"] = _holm_adjust(
            result_frame.loc[valid, "wilcoxon_p"].tolist()
        )
        result_frame.loc[valid, "paired_t_p_holm"] = _holm_adjust(
            result_frame.loc[valid, "paired_t_p"].tolist()
        )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result_frame.to_csv(output / "paired_statistics.csv", index=False)
    did_rows: List[Dict[str, object]] = []
    for comparator_name in sorted(set(frame["model"]) - {reference_name}):
        for metric in ("accuracy", "macro_f1"):
            did_rows.extend(
                sd_si_difference_in_differences(
                    frame,
                    reference_name,
                    comparator_name,
                    metric,
                    seed,
                )
            )
    did_frame = pd.DataFrame(did_rows)
    did_frame.to_csv(output / "sd_si_difference_in_differences.csv", index=False)
    (output / "statistical_policy.json").write_text(
        json.dumps(
            {
                "independent_unit": "subject",
                "seed_handling": "mean within subject before inference",
                "primary_test": "two-sided Wilcoxon signed-rank",
                "sensitivity_test": "paired t-test",
                "uncertainty": "subject-clustered nonparametric bootstrap, 10000 draws",
                "multiplicity": "Holm across all reported model-metric comparisons",
                "effect_sizes": [
                    "paired Cohen dz",
                    "matched-pairs rank-biserial",
                ],
                "missing_pairs": "inner join; n is reported for every comparison",
                "sd_si_estimand": "(reference_SD-reference_SI)-(comparator_SD-comparator_SI)",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return result_frame


def routing_specialization(records: pd.DataFrame) -> Dict[str, object]:
    required = {"expert", "anchor"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError("Routing records missing columns: %s" % sorted(missing))
    nmi = normalized_mutual_info_score(records["anchor"], records["expert"])
    matrix = pd.crosstab(
        records["expert"],
        records["anchor"],
        normalize="index",
    )
    return {
        "n_records": len(records),
        "normalized_mutual_information": float(nmi),
        "conditional_matrix": matrix,
    }
