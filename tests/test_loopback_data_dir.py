"""D14 回归：Windows 上新建数据目录必须仍是当前用户可写的。

旧行为：`Path.mkdir(mode=0o700)` 在 Windows 上不提供 POSIX 语义；在受限 ACL 的
宿主里会建出一个连当前用户都打不开的目录，随后 SQLite 报
`unable to open database file`，`scripts/serve.py` 起不来。

测试目录用 `tempfile.gettempdir()` 下自建的普通目录（不传 mode），
避免测试本身被同一问题挡住。
"""

from __future__ import annotations

import os
import shutil
import stat
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adapters.loopback.runtime import MemoryService  # noqa: E402


class DataDirUsableTest(unittest.TestCase):
    """新建或复用数据目录后，服务必须能真正写进去。"""

    def setUp(self) -> None:
        self.base = Path(tempfile.gettempdir()) / f"seekmem_d14_{uuid.uuid4().hex}"
        self.base.mkdir(exist_ok=True)  # no mode: usable on every platform
        self.addCleanup(shutil.rmtree, self.base, True)

    def test_new_data_dir_is_writable_by_the_current_user(self) -> None:
        service = MemoryService(self.base / "data", quiet=True)
        self.addCleanup(service.store.close)
        probe = service.data_dir / "probe.txt"
        probe.write_text("ok", encoding="utf-8")
        self.assertEqual(probe.read_text(encoding="utf-8"), "ok")
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(service.data_dir.stat().st_mode), 0o700)

    def test_existing_data_dir_keeps_its_content(self) -> None:
        data = self.base / "data"
        data.mkdir()
        (data / "keep.txt").write_text("keep", encoding="utf-8")
        service = MemoryService(data, quiet=True)
        self.addCleanup(service.store.close)
        self.assertEqual((data / "keep.txt").read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
