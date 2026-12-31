# *****************************************************************************
# Copyright (c) 2026 cuiyunhao-2026. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# *****************************************************************************

"""CPU checks for the mean benchmark's result table and exit status."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
VERIFIED_SHAPES = ["(500, 500)", "(1000, 1000)", "(2000, 2000)", "(3000, 3000)"]


def _run_benchmark(monkeypatch, mean, sample=None):
    """Use a single value per shape, tagged with its size unless a sample is given."""

    def normal(_loc, _scale, shape):
        return np.array([shape[0] if sample is None else sample])

    backend = SimpleNamespace(ndarray=SimpleNamespace(from_numpy=np.asarray), mean=mean)
    # Load the example's helper without changing sys.path or clearing unrelated imports.
    utils = SimpleNamespace(**runpy.run_path(str(EXAMPLES / "utils.py")))
    with monkeypatch.context() as local:
        local.setattr(np.random, "normal", normal)
        local.setitem(sys.modules, "asnumpy", backend)
        local.setitem(sys.modules, "loguru", SimpleNamespace(logger=Mock()))
        local.setitem(sys.modules, "utils", utils)
        benchmark = runpy.run_path(str(EXAMPLES / "09_mean.py"))
        return benchmark["main"]()


def _reported_shapes(stdout):
    shapes = []
    for line in stdout.splitlines():
        if line.startswith("("):
            shape, _, _ = line.partition("|")
            shapes.append(shape.strip())
    return shapes


def test_mean_benchmark_reports_all_verified_shapes(monkeypatch, capsys):
    """The script uses its own helper even if another utils module was imported first."""
    existing_utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "utils", existing_utils)
    status = _run_benchmark(monkeypatch, np.mean)
    assert status == 0
    assert sys.modules.get("utils") is existing_utils
    assert _reported_shapes(capsys.readouterr().out) == VERIFIED_SHAPES


@pytest.mark.parametrize("bad_mean", [0.0, np.nan, np.inf, -np.inf])
def test_mean_benchmark_rejects_bad_result_and_continues(monkeypatch, capsys, bad_mean):
    """A failure removes only its row and still sets a nonzero exit status."""
    rejected_size = 1000

    def mean(values):
        return bad_mean if int(values[0]) == rejected_size else np.mean(values)

    status = _run_benchmark(monkeypatch, mean)
    assert status == 1
    captured = capsys.readouterr()
    assert f"Mean verification failed for ({rejected_size}, {rejected_size})" in captured.err
    assert _reported_shapes(captured.out) == ["(500, 500)", "(2000, 2000)", "(3000, 3000)"]


@pytest.mark.parametrize(("sample", "offset"), [(0.0, 5e-9), (1e-6, 5e-11), (-1e-6, 5e-11)])
def test_mean_benchmark_accepts_small_errors(monkeypatch, capsys, sample, offset):
    """A small nonzero reference can pass on either side of zero."""
    status = _run_benchmark(monkeypatch, lambda values: np.mean(values) + offset, sample=sample)
    assert status == 0
    assert _reported_shapes(capsys.readouterr().out) == VERIFIED_SHAPES


@pytest.mark.parametrize(
    ("sample", "offset"),
    [(0.0, np.float64(1e-4)), (1e-6, 5e-9), (-1e-6, 1.07e-10)],
)
def test_mean_benchmark_rejects_excess_error(monkeypatch, capsys, sample, offset):
    """The absolute limit at zero is strict. Elsewhere divide by the mean's magnitude."""
    status = _run_benchmark(monkeypatch, lambda values: np.mean(values) + offset, sample=sample)
    assert status == 1
    captured = capsys.readouterr()
    assert "ValueError: Mean verification failed" in captured.err
    assert not _reported_shapes(captured.out)


def test_mean_benchmark_fails_if_every_case_raises(monkeypatch, capsys):
    """Total backend failure must leave no benchmark rows."""

    def fail(_):
        raise RuntimeError("simulated mean failure")

    status = _run_benchmark(monkeypatch, fail)
    assert status == 1
    captured = capsys.readouterr()
    assert captured.err.count("RuntimeError: simulated mean failure") == len(VERIFIED_SHAPES)
    assert not _reported_shapes(captured.out)
