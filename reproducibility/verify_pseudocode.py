#!/usr/bin/env python3
"""Compile every pseudocode source in algorithms/ and index the outputs.

Each algorithms/<method>.tex is a standalone LaTeX document. It is copied to
a private build folder as main.tex and compiled there with latexmk, so the
source folder stays clean and file names with spaces need no quoting.
SOURCE_DATE_EPOCH fixes the PDF dates, so a rebuild with the same TeX
installation reproduces the same PDF bytes.

Outputs, all under reproducibility/generated/:
  pseudocode_compiled/PCODE-NNN_<method>.pdf
  pseudocode_logs/PCODE-NNN.log
  pseudocode_index.csv
  pseudocode_compile_report.json
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS = ROOT / "algorithms"
GENERATED = ROOT / "reproducibility" / "generated"
BUILD = GENERATED / "pseudocode_build"
PDFS = GENERATED / "pseudocode_compiled"
LOGS = GENERATED / "pseudocode_logs"
EXPECTED_SOURCES = 100
COMMAND = [
    "latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
    "-file-line-error", "main.tex",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    return cleaned or "method"


def pdf_pages(path: Path) -> int:
    result = subprocess.run(
        ["pdfinfo", str(path)], check=True, capture_output=True, text=True
    ).stdout
    match = re.search(r"^Pages:\s+(\d+)", result, re.MULTILINE)
    if not match:
        raise RuntimeError(f"pdfinfo did not report pages for {path}")
    return int(match.group(1))


def main() -> None:
    sources = sorted(ALGORITHMS.glob("*.tex"), key=lambda path: path.name.lower())
    if len(sources) != EXPECTED_SOURCES:
        raise SystemExit(
            f"expected exactly {EXPECTED_SOURCES} .tex files in algorithms/, found {len(sources)}"
        )
    for directory in [BUILD, PDFS, LOGS]:
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
    env = dict(os.environ, SOURCE_DATE_EPOCH="0", FORCE_SOURCE_DATE="1")

    rows: list[dict[str, object]] = []
    for number, source in enumerate(sources, start=1):
        identifier = f"PCODE-{number:03d}"
        method = source.stem
        out_dir = BUILD / identifier
        out_dir.mkdir()
        shutil.copy2(source, out_dir / "main.tex")
        completed = subprocess.run(
            COMMAND, cwd=out_dir, capture_output=True, text=True, env=env
        )
        combined = completed.stdout + "\n" + completed.stderr
        combined = combined.replace(str(out_dir), "<BUILD_DIR>")
        combined = combined.replace(str(ROOT), "<REPOSITORY_ROOT>")
        log_path = LOGS / f"{identifier}.log"
        log_path.write_text(combined, encoding="utf-8", errors="replace")
        built = out_dir / "main.pdf"
        status = "compiled" if completed.returncode == 0 and built.exists() else "failed"
        target = PDFS / f"{identifier}_{safe_name(method)}.pdf"
        pages: int | str = ""
        pdf_hash = ""
        if status == "compiled":
            shutil.copy2(built, target)
            pages = pdf_pages(target)
            pdf_hash = sha256(target)
        rows.append({
            "id": identifier,
            "method": method,
            "source_tex": source.relative_to(ROOT).as_posix(),
            "source_sha256": sha256(source),
            "compile_command": "copy source to <BUILD_DIR>/main.tex; " + " ".join(COMMAND),
            "exit_code": completed.returncode,
            "status": status,
            "pdf_path": target.relative_to(ROOT).as_posix() if target.exists() else "",
            "pdf_sha256": pdf_hash,
            "pdf_pages": pages,
            "warning_lines": len(re.findall(r"(?:LaTeX|Package .+?) Warning", combined)),
            "compile_log": log_path.relative_to(ROOT).as_posix(),
            "compile_log_sha256": sha256(log_path),
        })
        print(f"[{identifier}] {method}: {status}", flush=True)
    shutil.rmtree(BUILD)

    fields = [
        "id", "method", "source_tex", "source_sha256", "compile_command",
        "exit_code", "status", "pdf_path", "pdf_sha256", "pdf_pages",
        "warning_lines", "compile_log", "compile_log_sha256",
    ]
    index_path = GENERATED / "pseudocode_index.csv"
    with index_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    failed = [row for row in rows if row["status"] != "compiled"]
    report = {
        "expected_sources": EXPECTED_SOURCES,
        "discovered_sources": len(sources),
        "compiled_pdfs": len(rows) - len(failed),
        "failed": len(failed),
        "total_pdf_pages": sum(int(row["pdf_pages"] or 0) for row in rows),
        "index_sha256": sha256(index_path),
        "status": "verified" if not failed and len(rows) == EXPECTED_SOURCES else "failed",
    }
    (GENERATED / "pseudocode_compile_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if report["status"] != "verified":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
