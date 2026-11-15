from __future__ import annotations

import csv
import glob
import itertools
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().parent / "statistical_results"
OUTPUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(20261115)
BOOTSTRAP_REPLICATES = 10_000


@dataclass(frozen=True)
class Counts:
    tn: int
    fp: int
    fn: int
    tp: int

    @property
    def negative(self) -> int:
        return self.tn + self.fp

    @property
    def positive(self) -> int:
        return self.fn + self.tp


def scalar_metrics(counts: Counts) -> dict[str, float]:
    tn, fp, fn, tp = counts.tn, counts.fp, counts.fn, counts.tp
    total = tn + fp + fn + tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / denominator) if denominator else 0.0
    return {
        "ACC": accuracy,
        "P": precision,
        "R": recall,
        "F1": f1,
        "MCC": mcc,
    }


def vector_metrics(tn: np.ndarray, fp: np.ndarray, fn: np.ndarray, tp: np.ndarray) -> dict[str, np.ndarray]:
    total = tn + fp + fn + tp
    precision_den = tp + fp
    recall_den = tp + fn
    precision = np.divide(tp, precision_den, out=np.zeros_like(tp, dtype=float), where=precision_den != 0)
    recall = np.divide(tp, recall_den, out=np.zeros_like(tp, dtype=float), where=recall_den != 0)
    f1_den = precision + recall
    f1 = np.divide(2 * precision * recall, f1_den, out=np.zeros_like(precision), where=f1_den != 0)
    accuracy = np.divide(tp + tn, total, out=np.zeros_like(tp, dtype=float), where=total != 0)
    mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, mcc_den, out=np.zeros_like(tp, dtype=float), where=mcc_den != 0)
    return {"ACC": accuracy, "P": precision, "R": recall, "F1": f1, "MCC": mcc}


def read_sequence_labels() -> dict[tuple[int, str], np.ndarray]:
    labels: dict[tuple[int, str], np.ndarray] = {}
    pattern = ROOT / "BacAlarm" / "test_data" / "APISet*" / "*.csv"
    for filename in sorted(glob.glob(str(pattern))):
        path = Path(filename)
        api_set = int(re.search(r"APISet(\d+)", str(path)).group(1))
        task = path.stem
        frame = pd.read_csv(path, usecols=["user_index", "user_type"])
        grouped = frame.groupby("user_index", sort=True)["user_type"].first()
        labels[(api_set, task)] = grouped.to_numpy(dtype=int)
    return labels


METRIC_LINE = re.compile(
    r"P=(?P<P>-?\d+(?:\.\d+)?)\s+R=(?P<R>-?\d+(?:\.\d+)?)\s+"
    r"ACC=(?P<ACC>-?\d+(?:\.\d+)?)\s+F1=(?P<F1>-?\d+(?:\.\d+)?)\s+"
    r"MCC=(?P<MCC>-?\d+(?:\.\d+)?)"
)


def parse_single_metric_file(filename: str) -> dict[str, float]:
    text = Path(filename).read_text(encoding="utf-8-sig")
    match = METRIC_LINE.search(text)
    if not match:
        raise ValueError(f"No metric line found in {filename}")
    return {name: float(value) for name, value in match.groupdict().items()}


def parse_standard_results() -> dict[tuple[str, int, str], dict[str, float]]:
    results: dict[tuple[str, int, str], dict[str, float]] = {}
    configurations = {
        "BacAlarm": ROOT / "BacAlarm" / "result" / "Heterogeneous" / "*.txt",
        "LogAnomaly": ROOT / "LogAnomaly" / "result" / "*.txt",
        "BACAD-R": ROOT / "BACAD" / "result" / "RandomForest" / "*.txt",
        "BACAD-S": ROOT / "BACAD" / "result" / "SVM" / "*.txt",
    }
    for method, pattern in configurations.items():
        for filename in glob.glob(str(pattern)):
            name = Path(filename).name
            match = re.search(r"APISet(\d+)_(Exploited|Malicious)", name)
            if not match:
                continue
            api_set = int(match.group(1))
            task = match.group(2)
            key = (method, api_set, task)
            if key in results:
                raise ValueError(f"Duplicate result for {key}")
            results[key] = parse_single_metric_file(filename)
    return results


def parse_brm_results() -> dict[tuple[str, int, str], dict[str, float]]:
    results: dict[tuple[str, int, str], dict[str, float]] = {}
    block_pattern = re.compile(
        r"File:\s+APISet(?P<api_set>\d+)_(?P<task>Exploited|Malicious)\.csv.*?"
        r"\[Top-50 based\].*?"
        r"Accuracy:\s+(?P<ACC>-?\d+(?:\.\d+)?).*?"
        r"Precision:\s+(?P<P>-?\d+(?:\.\d+)?).*?"
        r"Recall:\s+(?P<R>-?\d+(?:\.\d+)?).*?"
        r"F1 Score:\s+(?P<F1>-?\d+(?:\.\d+)?).*?"
        r"MCC:\s+(?P<MCC>-?\d+(?:\.\d+)?)",
        flags=re.DOTALL,
    )
    for filename in [ROOT / "BRM" / "evaluation_results_humhub.txt", ROOT / "BRM" / "evaluation_results_memos.txt"]:
        text = filename.read_text(encoding="utf-8-sig")
        for match in block_pattern.finditer(text):
            api_set = int(match.group("api_set"))
            task = match.group("task")
            results[("BRM", api_set, task)] = {
                metric: float(match.group(metric)) for metric in ["ACC", "P", "R", "F1", "MCC"]
            }
    return results


def parse_ivd_results() -> dict[tuple[str, int, str], dict[str, float]]:
    filename = ROOT / "IVD-HTTP" / "Test_for_IVD_HTTP_20251031_15_42_37.txt.csv"
    text = filename.read_text(encoding="utf-8-sig")
    pattern = re.compile(
        r"APISet(?P<api_set>\d+)_(?P<task>Malicious|Exploited)\s+"
        r"acc=(?P<ACC>-?\d+(?:\.\d+)?)\s+f1=(?P<F1>-?\d+(?:\.\d+)?)\s+"
        r"mcc=(?P<MCC>-?\d+(?:\.\d+)?)\s+auc=-?\d+(?:\.\d+)?\s+"
        r"p=(?P<P>-?\d+(?:\.\d+)?)\s+r=(?P<R>-?\d+(?:\.\d+)?)",
    )
    results: dict[tuple[str, int, str], dict[str, float]] = {}
    for match in pattern.finditer(text):
        api_set = int(match.group("api_set"))
        task = match.group("task")
        results[("IVD-HTTP", api_set, task)] = {
            metric: float(match.group(metric)) for metric in ["ACC", "P", "R", "F1", "MCC"]
        }
    return results


def reconstruct_counts(negative: int, positive: int, reported: dict[str, float]) -> tuple[Counts, float]:
    best: Counts | None = None
    best_error = float("inf")
    for tp in range(positive + 1):
        fn = positive - tp
        for fp in range(negative + 1):
            tn = negative - fp
            candidate = Counts(tn=tn, fp=fp, fn=fn, tp=tp)
            metrics = scalar_metrics(candidate)
            error = sum((round(metrics[name], 4) - round(reported[name], 4)) ** 2 for name in ["ACC", "P", "R", "F1", "MCC"])
            if error < best_error:
                best = candidate
                best_error = error
    if best is None or best_error > 1e-6:
        raise ValueError(
            f"Unable to reconstruct confusion matrix for negative={negative}, positive={positive}, "
            f"reported={reported}, best={best}, error={best_error}"
        )
    return best, best_error


def bootstrap_macro(
    method: str,
    task: str,
    confusion: dict[tuple[str, int, str], Counts],
) -> dict[str, tuple[float, float, float]]:
    samples = {metric: [] for metric in ["P", "R", "F1", "MCC"]}
    points = {metric: [] for metric in ["P", "R", "F1", "MCC"]}
    for api_set in range(1, 9):
        counts = confusion[(method, api_set, task)]
        point = scalar_metrics(counts)
        for metric in points:
            points[metric].append(point[metric])
        tp = RNG.binomial(counts.positive, counts.tp / counts.positive, size=BOOTSTRAP_REPLICATES)
        fn = counts.positive - tp
        fp = RNG.binomial(counts.negative, counts.fp / counts.negative, size=BOOTSTRAP_REPLICATES)
        tn = counts.negative - fp
        boot = vector_metrics(tn=tn, fp=fp, fn=fn, tp=tp)
        for metric in samples:
            samples[metric].append(boot[metric])
    summary: dict[str, tuple[float, float, float]] = {}
    for metric in samples:
        macro_boot = np.mean(np.stack(samples[metric], axis=1), axis=1)
        low, high = np.percentile(macro_boot, [2.5, 97.5])
        summary[metric] = (float(np.mean(points[metric])), float(low), float(high))
    return summary


def exact_sign_flip_pvalue(differences: np.ndarray) -> float:
    observed = abs(float(np.mean(differences)))
    statistics = []
    for signs in itertools.product([-1.0, 1.0], repeat=len(differences)):
        statistics.append(abs(float(np.mean(differences * np.asarray(signs)))))
    statistics_array = np.asarray(statistics)
    return float(np.mean(statistics_array >= observed - 1e-12))


def holm_adjust(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=float)
    running = 0.0
    m = len(pvalues)
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * pvalues[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def write_csv(filename: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with filename.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows: list[dict[str, object]]) -> str:
    if not rows:
        return ""
    columns = list(rows[0].keys())
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    return "\n".join(lines)


def main() -> None:
    sequence_labels = read_sequence_labels()
    reported: dict[tuple[str, int, str], dict[str, float]] = {}
    reported.update(parse_standard_results())
    reported.update(parse_brm_results())
    reported.update(parse_ivd_results())

    methods = ["IVD-HTTP", "LogAnomaly", "BRM", "BACAD-R", "BACAD-S", "BacAlarm"]
    tasks = ["Malicious", "Exploited"]
    expected_keys = {(method, api_set, task) for method in methods for api_set in range(1, 9) for task in tasks}
    missing = sorted(expected_keys - set(reported))
    extra = sorted(set(reported) - expected_keys)
    if missing or extra:
        raise ValueError(f"Result coverage mismatch. Missing={missing}; extra={extra}")

    confusion: dict[tuple[str, int, str], Counts] = {}
    reconstructed_rows: list[dict[str, object]] = []
    for key in sorted(reported):
        method, api_set, task = key
        labels = sequence_labels[(api_set, task)]
        if method == "LogAnomaly":
            labels = labels[5:]
        negative = int(np.sum(labels == 0))
        positive = int(np.sum(labels == 1))
        counts, error = reconstruct_counts(negative, positive, reported[key])
        confusion[key] = counts
        metrics = scalar_metrics(counts)
        reconstructed_rows.append(
            {
                "method": method,
                "api_set": api_set,
                "task": task,
                "n": negative + positive,
                "negative": negative,
                "positive": positive,
                "tn": counts.tn,
                "fp": counts.fp,
                "fn": counts.fn,
                "tp": counts.tp,
                "precision": f"{metrics['P']:.6f}",
                "recall": f"{metrics['R']:.6f}",
                "f1": f"{metrics['F1']:.6f}",
                "mcc": f"{metrics['MCC']:.6f}",
                "reconstruction_error": f"{error:.12f}",
            }
        )
    write_csv(OUTPUT / "reconstructed_confusion_matrices.csv", reconstructed_rows)

    count_rows = []
    for api_set in range(1, 9):
        violation_labels = sequence_labels[(api_set, "Malicious")]
        exploit_labels = sequence_labels[(api_set, "Exploited")]
        violation_neg = int(np.sum(violation_labels == 0))
        violation_pos = int(np.sum(violation_labels == 1))
        exploit_neg = int(np.sum(exploit_labels == 0))
        exploit_pos = int(np.sum(exploit_labels == 1))
        count_rows.append(
            {
                "api_set": api_set,
                "violation_n": violation_neg + violation_pos,
                "violation_negative": violation_neg,
                "violation_positive": violation_pos,
                "exploit_n": exploit_neg + exploit_pos,
                "exploit_negative": exploit_neg,
                "exploit_positive": exploit_pos,
            }
        )
    write_csv(OUTPUT / "sequence_counts.csv", count_rows)

    bootstrap_rows: list[dict[str, object]] = []
    bootstrap_json: dict[str, object] = {}
    for task in tasks:
        bootstrap_json[task] = {}
        for method in methods:
            summary = bootstrap_macro(method, task, confusion)
            bootstrap_json[task][method] = summary
            row: dict[str, object] = {"task": task, "method": method}
            for metric in ["P", "R", "F1", "MCC"]:
                point, low, high = summary[metric]
                row[f"{metric}_point"] = f"{point:.4f}"
                row[f"{metric}_low"] = f"{low:.4f}"
                row[f"{metric}_high"] = f"{high:.4f}"
            bootstrap_rows.append(row)
    write_csv(OUTPUT / "macro_bootstrap_95ci.csv", bootstrap_rows)
    (OUTPUT / "macro_bootstrap_95ci.json").write_text(json.dumps(bootstrap_json, indent=2), encoding="utf-8")

    permutation_rows: list[dict[str, object]] = []
    baselines = [method for method in methods if method != "BacAlarm"]
    for task in tasks:
        for metric in ["F1", "MCC"]:
            raw_pvalues = []
            provisional = []
            for baseline in baselines:
                differences = np.asarray(
                    [
                        scalar_metrics(confusion[("BacAlarm", api_set, task)])[metric]
                        - scalar_metrics(confusion[(baseline, api_set, task)])[metric]
                        for api_set in range(1, 9)
                    ],
                    dtype=float,
                )
                pvalue = exact_sign_flip_pvalue(differences)
                raw_pvalues.append(pvalue)
                provisional.append((baseline, differences, pvalue))
            adjusted = holm_adjust(raw_pvalues)
            for (baseline, differences, pvalue), adjusted_pvalue in zip(provisional, adjusted):
                permutation_rows.append(
                    {
                        "task": task,
                        "metric": metric,
                        "baseline": baseline,
                        "mean_difference": f"{np.mean(differences):.6f}",
                        "median_difference": f"{np.median(differences):.6f}",
                        "wins": int(np.sum(differences > 0)),
                        "ties": int(np.sum(np.isclose(differences, 0.0))),
                        "losses": int(np.sum(differences < 0)),
                        "exact_p": f"{pvalue:.6f}",
                        "holm_p": f"{adjusted_pvalue:.6f}",
                    }
                )
    write_csv(OUTPUT / "exact_paired_permutation.csv", permutation_rows)

    lines = [
        "# RQ1 statistical analysis",
        "",
        f"Bootstrap replicates: {BOOTSTRAP_REPLICATES:,}.",
        "The bootstrap unit is one complete user_index sequence. Positive and negative classes are resampled separately within each API set.",
        "The reported interval is the percentile 95% interval for the macro-average across the eight API sets.",
        "The exact paired permutation test uses the eight API-set metric differences and Holm correction across the five baseline configurations.",
        "Its scope is the evaluated functional modules in Humhub and Memos. It is not a cross-project inference.",
        "",
        "## Sequence counts",
        "",
        markdown_table(count_rows),
        "",
        "## Macro-average bootstrap intervals",
        "",
        markdown_table(bootstrap_rows),
        "",
        "## Exact paired permutation results",
        "",
        markdown_table(permutation_rows),
        "",
    ]
    (OUTPUT / "README.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote statistical analysis to {OUTPUT}")
    print(pd.DataFrame(bootstrap_rows).to_string(index=False))
    print(pd.DataFrame(permutation_rows).to_string(index=False))


if __name__ == "__main__":
    main()
