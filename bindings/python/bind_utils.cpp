/******************************************************************************
 * Copyright (c) 2025 AISS Group at Harbin Institute of Technology. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 ******************************************************************************/

#include <asnumpy/utils/cast.hpp>
#include <asnumpy/utils/npu_array.hpp>
#include <algorithm>
#include <cstdint>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

py::tuple BroadcastShapeVectors(const std::vector<int64_t>& shape_a, const std::vector<int64_t>& shape_b) {
    for (int64_t dim : shape_a) {
        if (dim < 0) {
            throw std::invalid_argument("negative dimensions are not allowed");
        }
    }
    for (int64_t dim : shape_b) {
        if (dim < 0) {
            throw std::invalid_argument("negative dimensions are not allowed");
        }
    }
    const size_t ndim = std::max(shape_a.size(), shape_b.size());
    py::tuple result(ndim);
    for (size_t i = 0; i < ndim; ++i) {
        const int64_t dim_a = i < ndim - shape_a.size() ? 1 : shape_a[i - (ndim - shape_a.size())];
        const int64_t dim_b = i < ndim - shape_b.size() ? 1 : shape_b[i - (ndim - shape_b.size())];
        if (dim_a != dim_b && dim_a != 1 && dim_b != 1) {
            throw std::invalid_argument("shapes cannot be broadcast together");
        }
        result[i] = (dim_a == 1) ? dim_b : dim_a;
    }
    return result;
}

void BindBroadcastShape(pybind11::module_& utils) {
    utils.def("broadcast_shape", &BroadcastShapeVectors, py::arg("shape_a"), py::arg("shape_b"));
    utils.def(
        "broadcast_shape", [](const NPUArray& a, const NPUArray& b) { return BroadcastShapeVectors(a.shape, b.shape); },
        py::arg("a"), py::arg("b"));
}

} // namespace

void bind_utils(pybind11::module_& utils) {
    pybind11::class_<NPUArray>(utils, "ndarray")
        .def(py::init<const std::vector<int64_t>&, py::dtype>(), py::arg("shape"), py::arg("dtype"),
             "Constructs an empty NPUArray with the given shape and dtype.")
        // One-argument construction must remain a deep copy.
        .def(py::init<const NPUArray&>(), "Copy constructor for NPUArray")
        // Keep _move required and keyword-only: ndarray(other) selects the copy constructor, while
        // ndarray(other, _move=True) selects this consuming constructor.
        .def(py::init([](NPUArray& other, bool move) {
                 if (!move) {
                     // The project's exception translator maps std::invalid_argument to
                     // Python ValueError; py::value_error would be caught as std::runtime_error.
                     throw std::invalid_argument("_move must be true for the internal consuming constructor");
                 }
                 return NPUArray(std::move(other));
             }),
             py::arg("other"), py::kw_only(), py::arg("_move"),
             "Internal consuming constructor; the source must not be used afterwards")
        .def("to_numpy", &NPUArray::ToNumpy)
        .def_static("from_numpy", &NPUArray::FromNumpy, py::arg("host_data"))
        .def(
            "astype",
            // Takes py::object, not py::dtype: py::dtype's caster is a strict isinstance check with
            // no conversion, so it would reject the scalar-type spellings NumPy users write
            // (np.float32) and accept only np.dtype("float32"). Normalizing here keeps direct
            // _core.ndarray users -- e.g. whatever ap.load() returns -- working.
            [](const NPUArray& self, const py::object& dtype) {
                return asnumpy::CastTo(self, NPUArray::GetACLDataType(py::dtype::from_args(dtype)));
            },
            py::arg("dtype"), "Cast the array to the given dtype on device, returning a new array.")
        .def_property_readonly("shape",
                               [](const NPUArray& self) {
                                   py::tuple shape_tuple(self.shape.size());
                                   for (size_t i = 0; i < self.shape.size(); ++i) {
                                       shape_tuple[i] = self.shape[i];
                                   }
                                   return shape_tuple;
                               })
        .def_property_readonly("dtype", [](const NPUArray& self) { return self.dtype; })
        .def_property_readonly("aclDtype", [](const NPUArray& self) { return static_cast<int>(self.aclDtype); })
        .def_property_readonly("ndim", [](const NPUArray& self) { return self.shape.size(); })
        .def_property_readonly("itemsize",
                               [](const NPUArray& self) { return NPUArray::GetDataTypeSize(self.aclDtype); })
        .def_property_readonly(
            "nbytes", [](const NPUArray& self) { return self.tensorSize * NPUArray::GetDataTypeSize(self.aclDtype); })
        .def_property_readonly("strides", [](const NPUArray& self) {
            auto itemsize = NPUArray::GetDataTypeSize(self.aclDtype);
            py::tuple byte_strides(self.strides.size());
            for (size_t i = 0; i < self.strides.size(); ++i) {
                byte_strides[i] = self.strides[i] * itemsize;
            }
            return byte_strides;
        });
    BindBroadcastShape(utils);
}
