"""Check the wheel without relying on a source checkout or a package registry."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile


def test_wheel_contains_migrations_and_legacy_imports(tmp_path):
    root = Path(__file__).resolve().parents[1]
    build = tmp_path / "build"
    shutil.copytree(
        root / "src" / "sc_rag",
        build / "src" / "sc_rag",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copy(root / "pyproject.toml", build)
    shutil.copy(root / "README.md", build)
    subprocess.run(
        [sys.executable, "-c", "from setuptools.build_meta import build_wheel; build_wheel('dist')"],
        cwd=build,
        check=True,
        timeout=60,
    )

    # Keep the installed tree separate from the build tree and the process cwd.
    site = tmp_path / "venv" / "lib" / "site-packages"
    with ZipFile(next((build / "dist").glob("*.whl"))) as wheel:
        wheel.extractall(site)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from pathlib import Path
import sc_rag
from rq.utils import import_attribute
from sc_rag.persistence import Database
from sc_rag.retrieval.bm25 import BM25Index
from sc_rag.search import BM25Index as LegacyIndex
from sc_rag.workers.dispatch import run_job

assert Path(sc_rag.__file__).resolve().is_relative_to(Path("venv/lib/site-packages").resolve())
assert LegacyIndex is BM25Index
assert import_attribute("sc_rag.tasks.run_job") is run_job
db = Database(Path("empty.sqlite"))
db.initialize()
session = db.create_session()
db.initialize()
assert db.list_sessions()[0]["id"] == session["id"]
db.engine.dispose()
""",
        ],
        env={**os.environ, "PYTHONPATH": str(site)},
        cwd=tmp_path,
        check=True,
        timeout=30,
    )
