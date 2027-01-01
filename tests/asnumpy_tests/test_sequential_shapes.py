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

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def helpers():
    # Load the NumPy-only helpers from this checkout without initializing the device extension.
    path = Path(__file__).resolve().parents[2] / "src/asnumpy/testing/_helper.py"
    spec = spec_from_file_location("asnumpy.testing._helper", path)
    assert spec is not None and spec.loader is not None
    testing = module_from_spec(spec)
    spec.loader.exec_module(testing)
    return testing


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize(
    ("shape", "expected_shape"),
    [
        ((np.int8(16), np.int8(16)), (16, 16)),
        ((np.uint8(20), np.uint8(15)), (20, 15)),
        (np.int64(5), (5,)),
        ((), ()),
        ((2, 0), (2, 0)),
    ],
)
def test_sequential_shapes(helpers, shape, expected_shape, order):
    ascending = helpers.shaped_arange(shape, dtype=np.int32, order=order, start=3)
    descending = helpers.shaped_reverse_arange(shape, dtype=np.int32, order=order)
    expected = np.arange(np.prod(expected_shape, dtype=np.int64), dtype=np.int32)
    np.testing.assert_array_equal(ascending, (expected + 3).reshape(expected_shape, order=order))
    np.testing.assert_array_equal(descending, expected[::-1].reshape(expected_shape, order=order))
    assert ascending.dtype == descending.dtype == np.int32


@pytest.mark.parametrize("name", ["shaped_arange", "shaped_reverse_arange"])
@pytest.mark.parametrize("dimension", [1.5, "3"])
def test_invalid_dimension_is_rejected(helpers, name, dimension):
    with pytest.raises(TypeError):
        getattr(helpers, name)((2, dimension))
