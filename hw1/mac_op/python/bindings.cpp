#include "../src/mac_op.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(mac_op_core, m) {
    m.doc() = "3D Tensor MAC operation";
    m.def("mac_op", &mac_op, "Compute MAC on 3D tensors");
}