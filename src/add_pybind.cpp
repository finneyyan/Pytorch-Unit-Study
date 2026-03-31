#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "add.h"

namespace py = pybind11;

// CPU fallback implementation
torch::Tensor add_cpu(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.sizes() == b.sizes(), "Input tensors must have the same shape");
    return a + b;
}

// CPU dispatch function (for consistency with CUDA version)
torch::Tensor add(torch::Tensor a, torch::Tensor b) {
    if (a.is_cuda()) {
        return add_cuda(a, b);
    } else {
        return add_cpu(a, b);
    }
}

PYBIND11_MODULE(torch_add_cuda, m) {
    m.doc() = "CUDA Add Operator Example";

    m.def("add", &add, "Element-wise add of two tensors",
          py::arg("a"),
          py::arg("b"));
}
