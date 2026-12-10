#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
REPRO = ROOT / "reproducibility"
GENERATED = REPRO / "generated"
PATCHES = REPRO / "patches"
RESULTS = ROOT / "experiments" / "results"

OUTCOME_FIELDS = (
    "bacc", "f1", "auc", "auprc", "ap", "ece", "brier",
    "f1_bestthr", "recall_at_1pct", "recall_at_5pct",
)
DESIGN_FIELDS = {
    "phase", "setting", "dataset", "task", "representation", "kind",
    "mechanism", "c", "seed", "method", "estimator", "stat", "prop_spec",
    "posterior_model", "separation", "alpha_true", "alpha_target", "rewire",
    "backbone", "lr", "wd", "hidden", "epoch", "cfg", "learning_rate",
    "batch_size", "epochs", "warm_epochs", "finetune_epochs", "risk_steps",
    "implementation", "prior_source", "selection_criterion", "selected",
    "status",
}
SUMMARY_MARKERS = (
    "summary", "paired", "contrast", "by_cell", "by_estimator", "adjacent",
    "steepest", "bootstrap", "hierarchical", "mixed_effects",
)


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def finite_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def canonical_result_paths(registry: dict[str, Any]) -> set[str]:
    paths: set[str] = set()
    for track in registry["tracks"]:
        value = track.get("canonical_results")
        if isinstance(value, str):
            paths.add(value)
        elif isinstance(value, list):
            paths.update(item for item in value if isinstance(item, str))
    return paths


def result_role(path: Path, canonical: set[str]) -> str:
    rel = relative(path)
    name = path.name.lower()
    if "superseded_fixedsize_sampling" in rel:
        return "superseded_raw"
    if "/audit/" in f"/{rel}/":
        return "diagnostic_audit"
    if rel in canonical:
        return "canonical_row_level" if path.suffix in {".csv", ".npz"} else "canonical"
    if path.suffix == ".log":
        return "execution_log"
    if "smoke" in name:
        return "smoke_diagnostic"
    if "temporal_native_predictions" in rel and path.suffix == ".npz":
        return "selected_prediction"
    if any(marker in name for marker in SUMMARY_MARKERS) or path.suffix == ".txt":
        return "derived_summary"
    if re.search(r"seed\d+", name):
        return "row_level_shard"
    if path.suffix == ".csv":
        return "row_level_other"
    return "supporting_result"


def build_result_inventory(registry: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, tuple[list[str], list[dict[str, str]]]]]:
    canonical = canonical_result_paths(registry)
    inventory: list[dict[str, Any]] = []
    loaded: dict[str, tuple[list[str], list[dict[str, str]]]] = {}
    for path in sorted(item for item in RESULTS.rglob("*")
                       if item.is_file() and not item.name.startswith(".")):
        rel = relative(path)
        row: dict[str, Any] = {
            "path": rel,
            "role": result_role(path, canonical),
            "format": path.suffix.lstrip(".").lower(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
            "rows": "",
            "columns": "",
            "seed_values": "",
            "runtime_field": "",
            "timed_rows": "",
            "recorded_seconds_sum": "",
            "status_counts": "",
            "error_rows": "",
        }
        if path.suffix.lower() == ".csv":
            fields, rows = read_csv(path)
            loaded[rel] = (fields, rows)
            row["rows"] = len(rows)
            row["columns"] = "|".join(fields)
            if "seed" in fields:
                row["seed_values"] = "|".join(sorted({item["seed"] for item in rows}))
            runtime = "secs" if "secs" in fields else "seconds" if "seconds" in fields else ""
            if runtime:
                values = [value for item in rows if (value := finite_float(item.get(runtime))) is not None]
                row["runtime_field"] = runtime
                row["timed_rows"] = len(values)
                row["recorded_seconds_sum"] = f"{sum(values):.3f}"
            if "status" in fields:
                row["status_counts"] = "|".join(
                    f"{key or '<blank>'}:{count}" for key, count in sorted(
                        Counter(item.get("status", "") for item in rows).items()
                    )
                )
            row["error_rows"] = sum(bool(item.get("error", "").strip()) for item in rows)
        inventory.append(row)
    return inventory, loaded


def verify_upstreams() -> list[dict[str, Any]]:
    fields, sources = read_csv(REPRO / "upstream_sources.csv")
    del fields
    patch_names = {
        "DEDPUL_TIcE": "dedpul_compatibility.patch",
        "SAR_PU": "sarpu_sklearn_compatibility.patch",
    }
    rows: list[dict[str, Any]] = []
    for source in sources:
        path = ROOT / source["local_path"]
        revision_kind = source["revision_kind"]
        observed = ""
        source_changes: list[str] = []
        patch_path = ""
        patch_hash = ""
        if revision_kind == "git_commit":
            if (path / ".git").exists():
                observed = subprocess.run(
                    ["git", "-C", str(path), "rev-parse", "HEAD"],
                    check=True, capture_output=True, text=True,
                ).stdout.strip()
                changed = subprocess.run(
                    ["git", "-C", str(path), "diff", "--name-only", "--",
                     "*.py", "*.R", "*.m", "*.cpp", "*.h", "*.json", "*.yaml", "*.yml"],
                    check=True, capture_output=True, text=True,
                ).stdout.splitlines()
                source_changes = sorted(item for item in changed if not item.endswith(".pyc"))
            elif (path / "UPSTREAM_REVISION").exists():


                observed = (path / "UPSTREAM_REVISION").read_text(
                    encoding="utf-8"
                ).strip()
                source_changes = ["archive snapshot; see declared patch files"]
            else:
                observed = "missing git metadata and UPSTREAM_REVISION marker"
            if source["component"] in patch_names and (path / ".git").exists():
                patch = subprocess.run(
                    ["git", "-C", str(path), "diff", "--no-ext-diff", "--binary", "--",
                     "*.py", "*.R", "*.m", "*.cpp", "*.h", "*.json", "*.yaml", "*.yml"],
                    check=True, capture_output=True, text=True,
                ).stdout
                target = PATCHES / patch_names[source["component"]]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(patch, encoding="utf-8")
                patch_path = relative(target)
                patch_hash = sha256(target)
            elif source["component"] in patch_names:
                target = PATCHES / patch_names[source["component"]]
                if target.exists():
                    patch_path = relative(target)
                    patch_hash = sha256(target)
        else:
            target = path / "Kernel_MPE_grad_threshold.py"
            observed = sha256(target)
        rows.append({
            "component": source["component"],
            "local_path": source["local_path"],
            "revision_kind": revision_kind,
            "expected_revision": source["pinned_revision"],
            "observed_revision": observed,
            "revision_match": int(observed == source["pinned_revision"]),
            "tracked_source_changes": "|".join(source_changes),
            "patch_path": patch_path,
            "patch_sha256": patch_hash,
            "status": "verified" if observed == source["pinned_revision"] else "mismatch",
        })
    return rows


def build_runtime_summaries(
    registry: dict[str, Any],
    loaded: dict[str, tuple[list[str], list[dict[str, str]]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    canonical = sorted(canonical_result_paths(registry))
    by_file: list[dict[str, Any]] = []
    by_method: list[dict[str, Any]] = []
    for rel in canonical:
        if rel not in loaded:
            continue
        fields, rows = loaded[rel]
        runtime = "secs" if "secs" in fields else "seconds" if "seconds" in fields else ""
        values = [value for row in rows if runtime and (value := finite_float(row.get(runtime))) is not None]
        by_file.append({
            "path": rel,
            "rows": len(rows),
            "timed_rows": len(values),
            "recorded_seconds_sum": f"{sum(values):.3f}" if values else "",
            "median_seconds": f"{statistics.median(values):.3f}" if values else "",
            "p95_seconds": f"{percentile(values, 0.95):.3f}" if values else "",
            "max_seconds": f"{max(values):.3f}" if values else "",
            "interpretation": "sum of per-row configuration runtimes; not project wall time",
        })
        groups: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            value = finite_float(row.get(runtime)) if runtime else None
            if value is not None:
                groups[row.get("method") or row.get("estimator") or row.get("stat") or "<none>"].append(value)
        for method, group in sorted(groups.items()):
            by_method.append({
                "path": rel,
                "method_or_estimator": method,
                "timed_rows": len(group),
                "recorded_seconds_sum": f"{sum(group):.3f}",
                "median_seconds": f"{statistics.median(group):.3f}",
                "p95_seconds": f"{percentile(group, 0.95):.3f}",
                "max_seconds": f"{max(group):.3f}",
            })
    return by_file, by_method


def filter_rows(rows: list[dict[str, str]], expression: str | None) -> list[dict[str, str]]:
    if not expression:
        return rows
    field, value = expression.split("=", 1)
    return [row for row in rows if row.get(field) == value]


def build_track_verification(
    registry: dict[str, Any],
    loaded: dict[str, tuple[list[str], list[dict[str, str]]]],
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for track in registry["tracks"]:
        result = track.get("canonical_results")
        if track["id"] == "mnist_control":
            cases = [
                (result[0], None, 220, "loss-level rows"),
                (result[1], "phase=mnist", 120, "official rows"),
            ]
        elif isinstance(result, str):
            expected = track.get("expected_rows_in_file", track.get("expected_rows", track.get("observed_rows", "")))
            cases = [(result, None, expected, "whole file")]
            if track.get("result_filter") and track.get("expected_rows_after_filter") is not None:
                cases.append((result, track["result_filter"], track["expected_rows_after_filter"], "declared filter"))
        else:
            cases = []
        for rel, expression, expected, scope in cases:
            present = rel in loaded
            observed = len(filter_rows(loaded[rel][1], expression)) if present else ""
            checks.append({
                "track_id": track["id"],
                "path": rel,
                "scope": scope if not expression else f"{scope}: {expression}",
                "expected_rows": expected,
                "observed_rows": observed,
                "row_count_match": int(present and str(observed) == str(expected)),
                "status": "verified" if present and str(observed) == str(expected) else "failed",
            })
    return checks


def build_observed_levels(
    registry: dict[str, Any],
    loaded: dict[str, tuple[list[str], list[dict[str, str]]]],
) -> dict[str, Any]:
    output: dict[str, Any] = {"generated_from": "canonical row-level CSVs", "files": {}}
    for rel in sorted(canonical_result_paths(registry)):
        if rel not in loaded:
            continue
        fields, rows = loaded[rel]
        levels: dict[str, Any] = {}
        for field in fields:
            values = sorted({row.get(field, "") for row in rows})
            if field in DESIGN_FIELDS or len(values) <= 12:
                levels[field] = values
            else:
                levels[field] = {"unique_value_count": len(values), "omitted_as_measurement": True}
        output["files"][rel] = {"rows": len(rows), "levels": levels}
    return output


def identity(row: dict[str, str]) -> str:
    fields = (
        "dataset", "task", "representation", "setting", "mechanism", "c",
        "alpha_target", "separation", "rewire", "backbone", "seed", "method",
        "estimator", "prop_spec", "lr", "wd", "hidden", "epoch", "cfg",
    )
    return "|".join(f"{field}={row[field]}" for field in fields if row.get(field, "") != "")


def build_anomaly_logs(
    registry: dict[str, Any],
    loaded: dict[str, tuple[list[str], list[dict[str, str]]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    canonical = sorted(canonical_result_paths(registry))
    events: list[dict[str, Any]] = []

    def add(event_type: str, path: str, row_number: Any, row: dict[str, str],
            observed: str, disposition: str, severity: str = "reported") -> None:
        events.append({
            "event_id": f"EVT-{len(events)+1:05d}",
            "event_type": event_type,
            "severity": severity,
            "path": path,
            "row_number": row_number,
            "dataset": row.get("dataset", ""),
            "mechanism": row.get("mechanism", ""),
            "c": row.get("c", ""),
            "seed": row.get("seed", ""),
            "method": row.get("method", row.get("estimator", "")),
            "configuration": identity(row),
            "observed": observed,
            "disposition": disposition,
        })

    for rel in canonical:
        if rel not in loaded:
            continue
        fields, rows = loaded[rel]
        for number, row in enumerate(rows, start=2):
            status = row.get("status", "").strip().lower()
            error = row.get("error", "").strip()
            if status and status != "ok":
                add("explicit_failure", rel, number, row,
                    f"status={status}; error={error}", "retained; not imputed", "failure")
            elif error:
                add("explicit_error", rel, number, row, error, "retained; not imputed", "failure")

            pred_rate = finite_float(row.get("pred_rate"))
            if pred_rate is not None and (pred_rate <= 0.001 or pred_rate >= 0.999):
                add("degenerate_fixed_threshold_prediction", rel, number, row,
                    f"pred_rate={pred_rate:g}",
                    "retained and reported; ranking metrics remain separate")

            for field in OUTCOME_FIELDS:
                value = row.get(field, "")
                if value and finite_float(value) is None:
                    try:
                        parsed = float(value)
                    except ValueError:
                        continue
                    if not math.isfinite(parsed):
                        add("nonfinite_metric", rel, number, row,
                            f"{field}={value}", "retained as missing/non-finite; not imputed")

            ratio = finite_float(row.get("alpha_estimation_ratio"))
            if ratio is None and row.get("method", "").startswith("bbe_"):
                numerator = finite_float(row.get("alpha_used"))
                denominator = finite_float(row.get("alpha_true"))
                if numerator is not None and denominator not in (None, 0.0):
                    ratio = numerator / denominator
            if ratio is not None and ratio > 10:
                add("extreme_prior_overestimate", rel, number, row,
                    f"alpha_used/alpha_reference={ratio:.6g}",
                    "retained; used to bound the overestimation claim")


    sarem_rel = "experiments/results/sarem_results.csv"
    missing_rows: list[dict[str, Any]] = []
    if sarem_rel in loaded:
        rows = loaded[sarem_rel][1]
        observed = {
            (row["dataset"], row["mechanism"], row["c"], row["seed"],
             row["method"], row["prop_spec"])
            for row in rows
        }
        for dataset in ["breast", "spambase", "mushroom", "adult", "bank"]:
            for mechanism in ["scar", "sar_indep", "sar_attr", "sar_gap", "sar_extreme"]:
                for c in ["0.3", "0.5"]:
                    for seed in ["0", "1", "2", "3", "4"]:
                        for method, spec in [("neg", "-"), ("scar_c", "-"),
                                             ("sar_em", "oracle"), ("sar_em", "all")]:
                            key = (dataset, mechanism, c, seed, method, spec)
                            if key not in observed:
                                row = dict(dataset=dataset, mechanism=mechanism, c=c,
                                           seed=seed, method=method, prop_spec=spec)
                                missing_rows.append(row)
                                add("missing_planned_run", sarem_rel, "", row,
                                    "no result row; numerical failure in execution log",
                                    "retained as missing; not imputed", "failure")


    add("superseded_design", "experiments/results/superseded_fixedsize_sampling/README.md", "", {},
        "fixed-size unequal-probability SAR sampling", "excluded from all reported summaries")
    add("excluded_diagnostic", "experiments/results/audit", "", {},
        "pre-final Fashion-MNIST learning-rate and sampler diagnostics", "retained for audit; excluded from summaries")
    add("historical_estimator_convention", "experiments/results/p1_results.csv", "", {"method": "tice_nnpu"},
        "historical TIcE convention was audited and replaced by BBE-to-nnPU in the headline roster",
        "raw rows retained; excluded from headline method table")

    summary_counter: Counter[tuple[str, str, str, str]] = Counter()
    for event in events:
        summary_counter[(event["event_type"], event["path"], event["dataset"], event["method"])] += 1
    summary = [
        {"event_type": key[0], "path": key[1], "dataset": key[2],
         "method": key[3], "event_count": count}
        for key, count in sorted(summary_counter.items())
    ]
    return events, summary, missing_rows


def build_execution_log_events() -> list[dict[str, Any]]:
    pattern = re.compile(r"failed|traceback|error|exception|non[- ]?finite|degenerat", re.I)
    rows: list[dict[str, Any]] = []
    for path in sorted(RESULTS.rglob("*.log")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                rows.append({
                    "path": relative(path),
                    "line_number": number,
                    "event_text": line.strip()[:1000],
                    "sha256_of_log": sha256(path),
                })
    return rows


def build_data_manifest() -> list[dict[str, Any]]:
    paths = [
        ROOT / "experiments/features/cifar_raw.npz",
        ROOT / "experiments/features/cifar_clip.npz",
        ROOT / "experiments/features/news_tfidf.npz",
        ROOT / "experiments/features/news_minilm.npz",
        ROOT / "experiments/features/uniprot_nucleus.npz",
        ROOT / "experiments/features/native_temporal/debian_vulnerability_temporal.npz",
        ROOT / "experiments/features/native_temporal/swissprot_nucleus_temporal.npz",
        ROOT / "experiments/features/native_temporal/experiment_protocol.json",
        ROOT / "experiments/features/native_temporal/provenance.json",
        ROOT / "experiments/features/graph/cora.tgz",
        ROOT / "experiments/features/graph/citeseer.tgz",
        ROOT / "experiments/features/end_to_end/cifar-10-python.tar.gz",
        ROOT / "experiments/features/end_to_end/FashionMNIST/raw/train-images-idx3-ubyte.gz",
        ROOT / "experiments/features/end_to_end/FashionMNIST/raw/train-labels-idx1-ubyte.gz",
        ROOT / "experiments/features/end_to_end/FashionMNIST/raw/t10k-images-idx3-ubyte.gz",
        ROOT / "experiments/features/end_to_end/FashionMNIST/raw/t10k-labels-idx1-ubyte.gz",
    ]
    roles = {
        "cifar_raw.npz": "frozen-representation raw-pixel vector input",
        "cifar_clip.npz": "frozen CLIP representation",
        "news_tfidf.npz": "TF-IDF representation",
        "news_minilm.npz": "frozen MiniLM representation",
        "uniprot_nucleus.npz": "static native-PU diagnostic cohort",
        "debian_vulnerability_temporal.npz": "processed prospective Debian cohort",
        "swissprot_nucleus_temporal.npz": "processed prospective Swiss-Prot cohort",
        "experiment_protocol.json": "frozen prospective boundary protocol",
        "provenance.json": "source snapshots and entity-linkage provenance",
        "cora.tgz": "LINQS graph source archive",
        "citeseer.tgz": "LINQS graph source archive",
        "cifar-10-python.tar.gz": "end-to-end CIFAR-10 source archive",
    }
    # A public archive that is absent from the local cache keeps the size and
    # checksum recorded by the last build that had it.
    previous: dict[str, dict[str, str]] = {}
    earlier = GENERATED / "data_artifact_manifest.csv"
    if earlier.exists():
        previous = {row["path"]: row for row in read_csv(earlier)[1]}
    rows = []
    for path in paths:
        prior = previous.get(relative(path), {})
        rows.append({
            "path": relative(path),
            "role": roles.get(path.name, "end-to-end Fashion-MNIST source archive"),
            "present": int(path.exists()),
            "size_bytes": path.stat().st_size if path.exists() else prior.get("size_bytes", ""),
            "sha256": sha256(path) if path.exists() else prior.get("sha256", ""),
            "included_in_core_reviewer_archive": int(
                path.exists() and (
                    "native_temporal" in path.as_posix()
                    or path.name == "uniprot_nucleus.npz"
                )
            ),
            "access": "bundled" if (
                path.exists() and (
                    "native_temporal" in path.as_posix()
                    or path.name == "uniprot_nucleus.npz"
                )
            ) else "public source or regenerable cache; checksum supplied" if path.exists()
            else "public source; absent from the local cache at this build; checksum from an earlier build"
            if prior.get("sha256") else "public source; not present at build time",
        })
    return rows


def main() -> None:
    GENERATED.mkdir(parents=True, exist_ok=True)
    PATCHES.mkdir(parents=True, exist_ok=True)
    registry = json.loads((REPRO / "experiment_registry.json").read_text(encoding="utf-8"))

    upstream = verify_upstreams()
    inventory, loaded = build_result_inventory(registry)
    runtime_file, runtime_method = build_runtime_summaries(registry, loaded)
    track_checks = build_track_verification(registry, loaded)
    observed_levels = build_observed_levels(registry, loaded)
    anomalies, anomaly_summary, sarem_missing = build_anomaly_logs(registry, loaded)
    log_events = build_execution_log_events()
    data_manifest = build_data_manifest()

    write_csv(GENERATED / "upstream_verification.csv", upstream, [
        "component", "local_path", "revision_kind", "expected_revision",
        "observed_revision", "revision_match", "tracked_source_changes",
        "patch_path", "patch_sha256", "status",
    ])
    write_csv(GENERATED / "result_inventory.csv", inventory, [
        "path", "role", "format", "size_bytes", "sha256", "rows", "columns",
        "seed_values", "runtime_field", "timed_rows", "recorded_seconds_sum",
        "status_counts", "error_rows",
    ])
    write_csv(GENERATED / "runtime_by_file.csv", runtime_file, [
        "path", "rows", "timed_rows", "recorded_seconds_sum", "median_seconds",
        "p95_seconds", "max_seconds", "interpretation",
    ])
    write_csv(GENERATED / "runtime_by_method.csv", runtime_method, [
        "path", "method_or_estimator", "timed_rows", "recorded_seconds_sum",
        "median_seconds", "p95_seconds", "max_seconds",
    ])
    write_csv(GENERATED / "track_verification.csv", track_checks, [
        "track_id", "path", "scope", "expected_rows", "observed_rows",
        "row_count_match", "status",
    ])
    (GENERATED / "observed_factor_levels.json").write_text(
        json.dumps(observed_levels, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_csv(GENERATED / "failure_degeneracy_log.csv", anomalies, [
        "event_id", "event_type", "severity", "path", "row_number", "dataset",
        "mechanism", "c", "seed", "method", "configuration", "observed",
        "disposition",
    ])
    write_csv(GENERATED / "anomaly_summary.csv", anomaly_summary, [
        "event_type", "path", "dataset", "method", "event_count",
    ])
    write_csv(GENERATED / "sarem_missing_runs.csv", sarem_missing, [
        "dataset", "mechanism", "c", "seed", "method", "prop_spec",
    ])
    write_csv(GENERATED / "execution_log_events.csv", log_events, [
        "path", "line_number", "event_text", "sha256_of_log",
    ])
    write_csv(GENERATED / "data_artifact_manifest.csv", data_manifest, [
        "path", "role", "present", "size_bytes", "sha256",
        "included_in_core_reviewer_archive", "access",
    ])

    failed_upstreams = [row for row in upstream if row["status"] != "verified"]
    failed_tracks = [row for row in track_checks if row["status"] != "verified"]
    report = {
        "schema_version": "1.0",
        "upstream_components": len(upstream),
        "upstream_revision_failures": len(failed_upstreams),
        "result_files": len(inventory),
        "canonical_result_files": sum(row["role"] == "canonical_row_level" for row in inventory),
        "track_row_count_checks": len(track_checks),
        "track_row_count_failures": len(failed_tracks),
        "failure_or_degeneracy_events": len(anomalies),
        "execution_log_event_lines": len(log_events),
        "sarem_missing_planned_rows": len(sarem_missing),
        "status": "verified" if not failed_upstreams and not failed_tracks and len(sarem_missing) == 10 else "failed",
    }
    (GENERATED / "artifact_build_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if report["status"] != "verified":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
