from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from leg_swing.pressure import iter_pressure_files
from leg_swing.questionnaire import parse_custom_questionnaire


def classify_file(path: Path) -> str:
    name = path.name.lower()
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return "questionnaire"
    if path.suffix.lower() in {".npy", ".npz", ".csv", ".tsv", ".txt"}:
        if any(token in name for token in ["pressure", "frame", "sensor", "tile"]):
            return "pressure"
        if any(token in name for token in ["coin", "target", "obstacle", "time", "performance"]):
            return "performance"
    return "unknown"


def build_manifest(root: Path) -> list[dict[str, str]]:
    files = []
    for path in root.rglob("*"):
        if path.is_file():
            files.append(
                {
                    "path": str(path.relative_to(root)),
                    "suffix": path.suffix.lower(),
                    "role": classify_file(path),
                    "size_bytes": str(path.stat().st_size),
                }
            )
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse Leg-swing study data repository.")
    parser.add_argument("--input", type=Path, default=Path("data/private"), help="Data repository/folder to scan.")
    parser.add_argument("--questionnaire", type=Path, help="Questionnaire XLSX file to parse.")
    parser.add_argument("--output", type=Path, default=Path("outputs/parsed"), help="Output directory.")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.input.exists():
        manifest = build_manifest(args.input)
    else:
        manifest = []
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    questionnaire = args.questionnaire
    if questionnaire is None:
        candidates = [args.input / item["path"] for item in manifest if item["role"] == "questionnaire"]
        questionnaire = candidates[0] if candidates else None

    if questionnaire and questionnaire.exists():
        long, summary, reliability = parse_custom_questionnaire(questionnaire)
        long.to_csv(args.output / "custom_questionnaire_long.csv", index=False)
        summary.to_csv(args.output / "custom_questionnaire_summary.csv", index=False)
        reliability.to_csv(args.output / "custom_questionnaire_reliability.csv", index=False)

    pressure_files = [str(path) for path in iter_pressure_files(args.input)] if args.input.exists() else []
    (args.output / "pressure_files.json").write_text(json.dumps(pressure_files, indent=2), encoding="utf-8")
    print(f"Wrote outputs to {args.output}")


if __name__ == "__main__":
    main()
