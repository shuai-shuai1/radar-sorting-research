# ============================================================================
# 注释副本：chapter3/tests/test_isolation.py
# 模块定位：source/release lock、归档 Baseline、Chapter 4 隔离、换行可移植
# 状态标记：测试
# 核心职责：source/release lock、归档 Baseline、Chapter 4 隔离、换行可移植
# 技术路径：由调用方输入 -> 本模块职责 -> 返回值或产物
# 输入/输出：输入输出和副作用请结合函数注释及原始实现确认。
# 来源说明：本项目新增实现；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from chapter3.utils import (
    PROJECT_ROOT,
    RELEASE_LOCK_PATH,
    SOURCE_LOCK_PATH,
    load_release_lock,
    sha256_lf_normalized,
    verify_release_lock,
    verify_source_lock,
)


# ------------------------------------------------------------------
# 【ClassDef：IsolationTest】类 IsolationTest：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：unittest.TestCase。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class IsolationTest(unittest.TestCase):
    # ------------------------------------------------------------------
    # 【FunctionDef：test_locked_baseline_and_chapter4_files_are_unchanged】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_locked_baseline_and_chapter4_files_are_unchanged(self) -> None:
        self.assertEqual(verify_source_lock(), {})

    # ------------------------------------------------------------------
    # 【FunctionDef：test_chapter3_release_files_are_unchanged】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_chapter3_release_files_are_unchanged(self) -> None:
        self.assertTrue(RELEASE_LOCK_PATH.is_file())
        self.assertEqual(verify_release_lock(), {})
        release = load_release_lock()
        self.assertEqual(release["data_identity"]["file_hash"], "sha256_full_content")
        self.assertEqual(release["data_identity"]["file_count"], 15)

    # ------------------------------------------------------------------
    # 【FunctionDef：test_archived_baseline_commit_is_available】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_archived_baseline_commit_is_available(self) -> None:
        with SOURCE_LOCK_PATH.open("r", encoding="utf-8") as handle:
            archived = json.load(handle)["archived_baseline"]
        git_dir = Path(
            os.environ.get(
                "CHAPTER3_ARCHIVE_GIT_DIR",
                archived.get("local_git_dir_hint", ""),
            )
        )
        if not git_dir.is_dir():
            self.skipTest(
                "portable checkout has no local archived git directory; provenance is locked by commit/blob id"
            )
        commit = subprocess.check_output(
            ["git", f"--git-dir={git_dir}", "rev-parse", archived["commit"]],
            text=True,
        ).strip()
        self.assertEqual(commit, archived["commit"])
        blob = subprocess.check_output(
            [
                "git",
                f"--git-dir={git_dir}",
                "rev-parse",
                f"{archived['commit']}:{archived['path']}",
            ],
            text=True,
        ).strip()
        self.assertEqual(blob, archived["git_blob_sha1"])

    # ------------------------------------------------------------------
    # 【FunctionDef：test_chapter4_does_not_import_chapter3】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_chapter4_does_not_import_chapter3(self) -> None:
        for relative_path in (
            "twostage/model.py",
            "twostage/train.py",
            "twostage/eval.py",
            "twostage/run.sh",
        ):
            source = (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
            self.assertNotIn("chapter3", source.lower(), relative_path)

    # ------------------------------------------------------------------
    # 【FunctionDef：test_source_hash_is_portable_across_line_endings】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_source_hash_is_portable_across_line_endings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            lf_path = Path(temporary_directory) / "lf.py"
            crlf_path = Path(temporary_directory) / "crlf.py"
            lf_path.write_bytes(b"line1\nline2\n")
            crlf_path.write_bytes(b"line1\r\nline2\r\n")
            self.assertEqual(
                sha256_lf_normalized(lf_path),
                sha256_lf_normalized(crlf_path),
            )


if __name__ == "__main__":
    unittest.main()
