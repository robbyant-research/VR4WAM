# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""The repository's own files agree with each other: dependency pins, document links and file headers."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = sorted(
    [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md"), *(ROOT / "benchmarks").glob("README.md"),
     *(ROOT / "benchmarks").glob("*/README.md")]
)


def test_requirements_txt_mirrors_pyproject():
    """``requirements.txt`` pins the packages of ``pyproject.toml``, in the same order."""
    block = re.search(r"^dependencies = \[\n(.*?)^\]", (ROOT / "pyproject.toml").read_text(), re.M | re.S).group(1)
    pyproject = re.findall(r'"([^"]+)"', block)
    requirements = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text().splitlines()
        if line.strip() and not line.startswith(("#", "--"))
    ]
    assert pyproject and requirements == pyproject


def test_relative_links_of_the_documents_exist():
    """Every relative link and image of a Markdown file points at a file or folder of the repository."""
    link = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)|(?:src|href|srcset)=\"([^\"#]+)\"")
    missing = []
    for document in DOCUMENTS:
        for match in link.finditer(document.read_text()):
            target = match.group(1) or match.group(2)
            if re.match(r"(https?|mailto):", target):
                continue
            if not (document.parent / target).exists():
                missing.append(f"{document.relative_to(ROOT)} -> {target}")
    assert len(DOCUMENTS) >= 8 and not missing, missing


def test_source_files_start_with_a_copyright_or_source_notice():
    """Every Python and shell file starts with a copyright line or names the project it was adapted from."""
    missing = []
    for folder in ("src", "scripts", "benchmarks", "tests"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.suffix not in {".py", ".sh"} or "__pycache__" in path.parts or not path.read_text().strip():
                continue
            head = "\n".join(path.read_text().splitlines()[:5])
            if "Copyright" not in head and "Adapted from" not in head:
                missing.append(str(path.relative_to(ROOT)))
    assert not missing, missing
