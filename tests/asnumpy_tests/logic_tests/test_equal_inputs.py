# *****************************************************************************
# Copyright (c) 2025 ISE Group at Harbin Institute of Technology. All Rights Reserved.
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

"""Additional input-contract tests for ``asnumpy.equal``."""

import numpy
import pytest

import asnumpy as ap


def _npu(data, dtype=numpy.float32):
    return ap.ndarray.from_numpy(numpy.array(data, dtype=dtype))


def test_equal_broadcast_shapes():
    """(7,) vs (1,) and (2,2) vs (1,1) broadcast like NumPy and return bool."""
    a = numpy.array([-3, -2, -1, 0, 1, 2, 3], dtype=numpy.float32)
    b = numpy.array([0.5], dtype=numpy.float32)
    result = ap.equal(_npu(a), _npu(b))
    numpy.testing.assert_array_equal(result.to_numpy(), numpy.equal(a, b))
    assert result.dtype == numpy.dtype(numpy.bool_)

    m1 = numpy.array([[0.0, 1.0], [1.0, 0.0]], dtype=numpy.float32)
    m2 = numpy.array([[0.0, 0.0]], dtype=numpy.float32)
    numpy.testing.assert_array_equal(ap.equal(_npu(m1), _npu(m2)).to_numpy(), numpy.equal(m1, m2))


def test_equal_python_scalar_on_left():
    arr = _npu([-0.5, 0.5, 1.5])
    numpy.testing.assert_array_equal(
        ap.equal(0.5, arr).to_numpy(), numpy.equal(0.5, arr.to_numpy())
    )


def test_equal_numpy_scalar_on_both_sides():
    arr = _npu([1.0, 2.0, 3.0])
    scalar = numpy.float32(2.0)
    expected = numpy.equal(scalar, arr.to_numpy())
    numpy.testing.assert_array_equal(ap.equal(arr, scalar).to_numpy(), expected)
    numpy.testing.assert_array_equal(ap.equal(scalar, arr).to_numpy(), expected)


def test_equal_numpy_scalar_with_zero_dim_device_array():
    dev_scalar = ap.ndarray.from_numpy(numpy.array(2.0, dtype=numpy.float32))
    np_scalar = numpy.float32(2.0)
    numpy.testing.assert_array_equal(ap.equal(np_scalar, dev_scalar).to_numpy(), True)
    numpy.testing.assert_array_equal(ap.equal(dev_scalar, np_scalar).to_numpy(), True)


def test_equal_host_array_and_device_array():
    host = numpy.array([1.0, 2.0, 3.0], dtype=numpy.float32)
    dev = _npu([1.0, 0.0, 3.0])
    expected = numpy.equal(host, dev.to_numpy())
    numpy.testing.assert_array_equal(ap.equal(host, dev).to_numpy(), expected)
    numpy.testing.assert_array_equal(ap.equal(dev, host).to_numpy(), expected)


def test_equal_dtype_parameter():
    a = _npu([1.0, 2.0])
    b = _npu([1.0, 3.0])
    numpy.testing.assert_array_equal(
        ap.equal(a, b, dtype=numpy.bool_).to_numpy(), numpy.equal([1.0, 2.0], [1.0, 3.0])
    )
    with pytest.raises(TypeError, match="boolean output dtype"):
        ap.equal(a, b, dtype=numpy.float32)
