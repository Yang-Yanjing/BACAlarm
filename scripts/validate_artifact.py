from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

REQUIRED = [
    ROOT / "API_Traffic_Generator" / "Mining_API_Knowledge" / "main.py",
    ROOT / "API_Traffic_Generator" / "Simulating_Composite_API_Traffic" / "traffic_data_generation.py",
    ROOT / "BACDetector" / "MainTestSQ.py",
    ROOT / "experiments" / "RQ1" / "statistical_analysis" / "statistical_analysis.py",
    ROOT / "experiments" / "RQ2" / "API_Discovery_code" / "api-discovery-clean.py",
    ROOT / "experiments" / "RQ3" / "MainTestSQ.py",
    ROOT / "experiments" / "RQ4" / "Main_DetectionSHAP.py",
    ROOT / "experiments" / "RQ5" / "BacAlarm" / "MainTestSQ.py",
]

FORBIDDEN_TEXT = {
    "legacy /root path": re.compile(r"[\"']/root/"),
    "legacy /home path": re.compile(r"[\"']/home/"),
    "literal API key": re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
}


def main() -> int:
    failures: list[str] = []

    for path in REQUIRED:
        if not path.is_file():
            failures.append(f"missing required file: {path.relative_to(ROOT)}")

    archives = sorted(ROOT.rglob("*.zip"))
    for path in archives:
        failures.append(f"archive should be unpacked: {path.relative_to(ROOT)}")

    python_files = sorted(ROOT.rglob("*.py"))
    for path in python_files:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        try:
            compile(text, str(path), "exec")
        except SyntaxError as exc:
            failures.append(f"syntax error: {path.relative_to(ROOT)}:{exc.lineno}: {exc.msg}")
        for label, pattern in FORBIDDEN_TEXT.items():
            if pattern.search(text):
                failures.append(f"{label}: {path.relative_to(ROOT)}")

    if failures:
        print("Artifact validation failed:")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print(f"Artifact validation passed: {len(python_files)} Python files, no ZIP archives, and no literal credentials or legacy absolute paths.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

