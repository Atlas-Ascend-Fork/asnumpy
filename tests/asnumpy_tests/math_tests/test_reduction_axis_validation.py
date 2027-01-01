# *****************************************************************************
# Copyright (c) 2025 AISS Group at Harbin Institute of Technology. All Rights Reserved.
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

"""归约算子的 axis 越界校验（issue #146）

sum/prod/nansum/nanprod 与 max/min/amax/amin/nanmax/nanmin 曾经把未校验的
axis 直接用于索引 / 擦除 std::vector<int64_t> shape，越界时造成堆越界写，
之后才由 ACL 报晦涩错误码。修复后所有入口在触碰 shape 之前归一化并校验
axis，越界时抛 ValueError（与 NumPy AxisError 一致）。
"""

import numpy
import pytest

import asnumpy as ap

REDUCERS = [
    ap.sum,
    ap.prod,
    ap.nansum,
    ap.nanprod,
    ap.max,
    ap.min,
    ap.amax,
    ap.amin,
    ap.nanmax,
    ap.nanmin,
]

HOST = numpy.arange(6.0, dtype=numpy.float32).reshape(2, 3)


def _host_array():
    return ap.ndarray.from_numpy(HOST.copy())


@pytest.mark.parametrize("reduce", REDUCERS, ids=lambda fn: fn.__name__)
@pytest.mark.parametrize("axis", [2, 3, -3, -4, 100])
@pytest.mark.parametrize("keepdims", [False, True])
def test_rejects_out_of_range_axis(reduce, axis, keepdims):
    """越界 axis（正 / 负）必须在进入 ACL 之前被拒绝"""
    with pytest.raises(ValueError):
        reduce(_host_array(), axis=axis, keepdims=keepdims)


@pytest.mark.parametrize("reduce", REDUCERS, ids=lambda fn: fn.__name__)
@pytest.mark.parametrize("keepdims", [False, True])
def test_negative_axis_matches_numpy(reduce, keepdims):
    """归一化后的负 axis 结果与 NumPy 一致"""
    result = reduce(_host_array(), axis=-1, keepdims=keepdims)
    expected = getattr(numpy, reduce.__name__)(HOST, axis=-1, keepdims=keepdims)
    numpy.testing.assert_array_equal(result.to_numpy(), expected)
