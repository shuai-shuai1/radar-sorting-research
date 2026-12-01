from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import zipfile

from .utils import (
    CHAPTER3_ROOT,
    RELEASE_LOCK_PATH,
    require_release_lock,
    require_source_lock,
    sha256_file,
)


COMMON_REQUIRED = (
    "pair_report.json",
    "pair_comparison.png",
    "baseline/final_report.json",
    "baseline/history.json",
    "baseline/experiment_config.json",
    "baseline/data_file_manifest.json",
    "baseline/source_lock_snapshot.json",
    "baseline/training_curves.png",
    "baseline/confusion_valid.png",
    "baseline/confusion_targetmini.png",
    "baseline/confusion_testing_loader.png",
    "block_ms/final_report.json",
    "block_ms/history.json",
    "block_ms/experiment_config.json",
    "block_ms/data_file_manifest.json",
    "block_ms/source_lock_snapshot.json",
    "block_ms/training_curves.png",
    "block_ms/branch_weights.png",
    "block_ms/confusion_valid.png",
    "block_ms/confusion_targetmini.png",
    "block_ms/confusion_testing_loader.png",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect lightweight Chapter 3 results")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runs-root", type=Path, default=CHAPTER3_ROOT / "artifacts" / "runs")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--server-log", type=Path, default=None)
    parser.add_argument("--preflight-report", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    require_release_lock()
    require_source_lock()
    run_root = args.runs_root.expanduser().resolve() / args.run_id
    if not run_root.is_dir():
        raise FileNotFoundError(f"run directory does not exist: {run_root}")
    files = [run_root / relative_path for relative_path in COMMON_REQUIRED]
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "result collection is incomplete: " + ", ".join(str(path) for path in missing)
        )

    extras = [("release_lock", RELEASE_LOCK_PATH)]
    for label, path in (
        ("server_log", args.server_log),
        ("preflight_report", args.preflight_report),
    ):
        if path is None:
            continue
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"{label} does not exist: {resolved}")
        extras.append((label, resolved))

    output_path = (
        args.output.expanduser().resolve()
        if args.output is not None
        else CHAPTER3_ROOT / "artifacts" / f"{args.run_id}_results.zip"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite result bundle: {output_path}")

    manifest = {
        "schema_version": 1,
        "run_id": args.run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_files_included": False,
        "files": [],
    }
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive_name = path.relative_to(run_root).as_posix()
            archive.write(path, archive_name)
            manifest["files"].append(
                {
                    "path": archive_name,
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        for label, path in extras:
            archive_name = f"support/{label}{path.suffix}"
            archive.write(path, archive_name)
            manifest["files"].append(
                {
                    "path": archive_name,
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        archive.writestr(
            "bundle_manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2),
        )
    print(f"result_bundle={output_path}")


if __name__ == "__main__":
    main()
