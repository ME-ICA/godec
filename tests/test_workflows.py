"""Tests for the godec command-line interface."""

import json
import subprocess
import sys

import pytest

import godec
from godec.workflows import godec as godec_workflow


def test_parser_defaults(testdata):
    """Only the data and mask are required, and the defaults match godec_fmri."""
    options = godec_workflow._get_parser().parse_args(
        ["-d", testdata["func"], "-m", testdata["mask"]]
    )
    assert vars(options) == {
        "in_file": testdata["func"],
        "mask": testdata["mask"],
        "out_dir": ".",
        "prefix": "",
        "method": "greedy",
        "ranks": [4],
        "rank_step_size": 2,
        "iterated_power": 2,
        "wavelet": False,
        "norm_mode": "vn",
        "rng": None,
    }


def test_parser_all_options(testdata):
    """Every option is parsed into the matching godec_fmri argument."""
    options = godec_workflow._get_parser().parse_args(
        [
            "--data",
            testdata["func"],
            "--mask",
            testdata["mask"],
            "--out-dir",
            "out",
            "--prefix",
            "sub-01",
            "--method",
            "standard",
            "--ranks",
            "2",
            "4",
            "--increment",
            "1",
            "--power",
            "3",
            "--wavelet",
            "--norm_mode",
            "dm",
            "--seed",
            "5",
        ]
    )
    assert vars(options) == {
        "in_file": testdata["func"],
        "mask": testdata["mask"],
        "out_dir": "out",
        "prefix": "sub-01",
        "method": "standard",
        "ranks": [2, 4],
        "rank_step_size": 1,
        "iterated_power": 3,
        "wavelet": True,
        "norm_mode": "dm",
        "rng": 5,
    }


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "the following arguments are required"),
        (["-d", "missing.nii.gz", "-m", "missing.nii.gz"], "does not exist"),
        (["-d", "{func}", "-m", "{mask}", "--method", "fast"], "invalid choice"),
        (["-d", "{func}", "-m", "{mask}", "--norm_mode", "zscore"], "invalid choice"),
        (["-d", "{func}", "-m", "{mask}", "--ranks", "two"], "invalid int value"),
    ],
)
def test_parser_errors(testdata, capsys, args, message):
    """Bad command-line arguments exit with a helpful message."""
    args = [arg.format(**testdata) if arg.startswith("{") else arg for arg in args]
    with pytest.raises(SystemExit) as exc_info:
        godec_workflow._get_parser().parse_args(args)

    assert exc_info.value.code == 2
    assert message in capsys.readouterr().err


def test_version_flag(capsys):
    """The --version flag prints the package version."""
    with pytest.raises(SystemExit) as exc_info:
        godec_workflow._main(["--version"])

    assert exc_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"godec {godec.__version__}"


def test_main_standard_dm(testdata, tmp_path):
    """The command-line workflow writes the expected files."""
    args = [
        "-d",
        testdata["func"],
        "-m",
        testdata["mask"],
        "--out-dir",
        str(tmp_path),
        "--prefix",
        "TEST",
        "--method",
        "standard",
        "--ranks",
        "2",
        "4",
        "6",
        "--norm_mode",
        "dm",
        "--seed",
        "0",
    ]
    godec_workflow._main(args)

    out_files = ["dataset_description.json"]
    for rank in (2, 4, 6):
        out_files += [
            f"TEST_rank-{rank}_desc-GODEC_bold.nii.gz",
            f"TEST_rank-{rank}_desc-GODEC_lowrankts.nii.gz",
            f"TEST_rank-{rank}_desc-GODEC_errorts.nii.gz",
            f"TEST_rank-{rank}_desc-GODECReconstructed_bold.nii.gz",
        ]

    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(out_files)

    metadata = json.loads((tmp_path / "dataset_description.json").read_text())
    settings = metadata["GeneratedBy"][0]["GODECSettings"]
    assert settings["method"] == "standard"
    assert settings["normalization"] == "dm"
    assert settings["ranks"] == [2, 4, 6]


def test_module_entry_point(testdata, tmp_path):
    """The workflow can be run in a fresh interpreter with ``python -m``."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "godec.workflows.godec",
            "-d",
            testdata["func"],
            "-m",
            testdata["mask"],
            "--out-dir",
            str(tmp_path),
            "--ranks",
            "2",
            "--seed",
            "0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "dataset_description.json").is_file()
    assert (tmp_path / "rank-2_desc-GODEC_bold.nii.gz").is_file()
