"""Validate and package the IERG4320/IEMS5726A course project submission ZIP."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

REQUIRED_DIRS = ("source_code", "application")
FORBIDDEN_SUFFIXES = {".pt", ".pth", ".ckpt", ".onnx", ".mp4", ".m4a", ".mov", ".db", ".sqlite", ".sqlite3", ".pyc"}
EXCLUDED_DIR_NAMES = {"__pycache__", ".git", ".venv", "venv", "instance", ".pytest_cache", ".mypy_cache"}
EXCLUDED_FILE_NAMES = {".DS_Store", "Thumbs.db"}


def collect_files(root: Path) -> tuple[list[Path], list[Path]]:
    """Collect allowed submission files and flag any forbidden files inside submission folders."""
    included: list[Path] = []
    blocked: list[Path] = []

    for top_dir_name in REQUIRED_DIRS:
        top_dir = root / top_dir_name
        if not top_dir.exists():
            continue
        for path in sorted(top_dir.rglob("*")):
            if path.is_dir():
                continue
            rel_parts = path.relative_to(root).parts
            if any(part in EXCLUDED_DIR_NAMES for part in rel_parts):
                continue
            if path.name in EXCLUDED_FILE_NAMES:
                continue
            if path.suffix.lower() in FORBIDDEN_SUFFIXES:
                blocked.append(path)
                continue
            included.append(path)
    return included, blocked


def validate_submission(root: Path) -> tuple[list[str], list[str], list[Path]]:
    """Validate submission directory structure, forbidden artifacts, and MODEL_LINK.md status."""
    errors: list[str] = []
    warnings: list[str] = []

    for dir_name in REQUIRED_DIRS:
        target = root / dir_name
        if not target.is_dir():
            errors.append(f"Missing required directory: {dir_name}/")

    included, blocked = collect_files(root)
    if blocked:
        for item in blocked:
            rel = item.relative_to(root)
            errors.append(f"Forbidden artifact inside submission tree (exclude or move to local_artifacts/): {rel}")

    if not included:
        errors.append("No files collected for submission.")

    model_link_path = root / "application" / "MODEL_LINK.md"
    if not model_link_path.is_file():
        errors.append("Missing required file: application/MODEL_LINK.md")
    else:
        content = model_link_path.read_text(encoding="utf-8")
        if "TODO_PUBLIC_MODEL_URL" in content:
            warnings.append(
                "application/MODEL_LINK.md still contains 'TODO_PUBLIC_MODEL_URL'. "
                "Replace it with a public download URL before final submission."
            )

    return errors, warnings, included


def build_zip(root: Path, output_path: Path, dry_run: bool = False) -> int:
    """Validate submission tree and write ZIP archive unless dry_run is True."""
    errors, warnings, included = validate_submission(root)

    print(f"Submission root : {root}")
    print(f"Files selected  : {len(included)}")
    for path in included:
        print(f"  + {path.relative_to(root)}")

    for warn in warnings:
        print(f"[WARNING] {warn}")

    if errors:
        for err in errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    if dry_run:
        print(f"[DRY-RUN] Validation passed ({len(included)} files). No ZIP written.")
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in included:
            zf.write(path, arcname=str(path.relative_to(root)))

    size_kb = output_path.stat().st_size / 1024
    print(f"[OK] Wrote submission archive: {output_path} ({size_kb:.1f} KB, {len(included)} files)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and package IERG4320/IEMS5726A submission ZIP.")
    project_root = Path(__file__).resolve().parent.parent
    default_out = project_root / "local_artifacts" / "submission" / "GroupXX_submission.zip"
    parser.add_argument("--dry-run", action="store_true", help="List files and run checks without creating ZIP.")
    parser.add_argument("--output", type=Path, default=default_out, help="Output ZIP file path.")
    args = parser.parse_args()
    return build_zip(project_root, args.output.resolve(), dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
