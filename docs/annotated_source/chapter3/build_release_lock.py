# ============================================================================
# 注释副本：chapter3/build_release_lock.py
# 模块定位：生成不可变 release_lock；默认拒绝覆盖，force 才允许
# 状态标记：发布工具
# 核心职责：生成不可变 release_lock；默认拒绝覆盖，force 才允许
# 技术路径：由调用方输入 -> 本模块职责 -> 返回值或产物
# 输入/输出：输入输出和副作用请结合函数注释及原始实现确认。
# 来源说明：本项目新增实现；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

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


# ------------------------------------------------------------------
# 【FunctionDef：_parse_args】函数 _parse_args：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：无显式业务参数。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
# 【关键步骤】配置入口：解析命令行参数，参数值将进入实验身份与产物记录。
def _parse_args() -> argparse.Namespace:
    # 【关键步骤】配置入口：解析命令行参数，参数值将进入实验身份与产物记录。
    parser = argparse.ArgumentParser(description="Build the immutable Chapter 3 server release lock")
    parser.add_argument("--data-root", type=Path, default=CHAPTER3_ROOT.parent)
    parser.add_argument("--output", type=Path, default=RELEASE_LOCK_PATH)
    parser.add_argument("--force", action="store_true")
    # 【关键步骤】配置入口：解析命令行参数，参数值将进入实验身份与产物记录。
    return parser.parse_args()


# ------------------------------------------------------------------
# 【FunctionDef：main】组织本脚本的端到端执行流程。
# 参数：无显式业务参数。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def main() -> None:
    # 【关键步骤】配置入口：解析命令行参数，参数值将进入实验身份与产物记录。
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
