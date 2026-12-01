from __future__ import annotations

import argparse
from pathlib import Path

from .data import DataConfig, data_file_manifest, data_manifest_fingerprint
from .utils import (
    CHAPTER3_ROOT,
    OFFICIAL_SEED,
    RELEASE_LOCK_FILES,
    RELEASE_LOCK_PATH,
    SOURCE_LOCK_PATH,
    dump_json,
    project_git_commit,
    require_source_lock,
    sha256_lf_normalized,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the immutable Chapter 3 server release lock")
    parser.add_argument("--data-root", type=Path, default=CHAPTER3_ROOT.parent)
    parser.add_argument("--output", type=Path, default=RELEASE_LOCK_PATH)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    require_source_lock()
    output_path = args.output.expanduser().resolve()
    if output_path.exists() and not args.force:
        raise FileExistsError(f"refusing to overwrite release lock without --force: {output_path}")

    missing = [relative for relative in RELEASE_LOCK_FILES if not (CHAPTER3_ROOT / relative).is_file()]
    if missing:
        raise FileNotFoundError("release files are missing: " + ", ".join(missing))

    data_config = DataConfig(data_root=str(args.data_root), seed=OFFICIAL_SEED).normalized()
    data_manifest = data_file_manifest(data_config)
    release_lock = {
        "schema_version": 1,
        "chapter": 3,
        "hash_mode": "sha256_lf_normalized",
        "locked_files": {
            relative: sha256_lf_normalized(CHAPTER3_ROOT / relative)
            for relative in RELEASE_LOCK_FILES
        },
        "data_identity": {
            "file_hash": "sha256_full_content",
            "manifest_fingerprint": "sha256",
            "fingerprint": data_manifest_fingerprint(data_manifest),
            "file_count": len(data_manifest),
            "files": data_manifest,
        },
        "protected_source_lock_sha256": sha256_lf_normalized(SOURCE_LOCK_PATH),
        "project_git_commit": project_git_commit(),
    }
    dump_json(output_path, release_lock)
    print(f"release_lock={output_path}")
    print(f"data_fingerprint={release_lock['data_identity']['fingerprint']}")


if __name__ == "__main__":
    main()
