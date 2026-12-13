import sys
from pathlib import Path

import pytest

from dpit.cli.make_synthetic import main as generate_example
from dpit.data import assert_group_isolation, load_annual_archive, load_process_archive, load_split


def test_example_archives_follow_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys, "argv", ["dpit-make-example", "--output-dir", str(tmp_path), "--seed", "2027"]
    )
    generate_example()

    process = load_process_archive(tmp_path / "process_source.npz")
    annual = load_annual_archive(tmp_path / "annual_yield.npz")
    source_split = load_split(tmp_path / "source_split.npz", process.sample_count)
    annual_split = load_split(tmp_path / "annual_split.npz", annual.sample_count)
    assert_group_isolation(process.arrays["group_id"], source_split)
    assert_group_isolation(annual.arrays["group_id"], annual_split)
