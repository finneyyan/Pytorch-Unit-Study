# Pybind11 连接 C++ 与 Python 关键要素

## 1. 头文件引入

```cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>   // PyTorch 扩展专用头文件
```

- `pybind11/pybind11.h`：提供 Python 绑定能力
- `torch/extension.h`：提供 `torch::Tensor` 类型和 `TORCH_CHECK` 宏

## 2. 函数签名使用 `torch::Tensor`

```cpp
torch::Tensor add_cpu(torch::Tensor a, torch::Tensor b);
torch::Tensor add(torch::Tensor a, torch::Tensor b);
```

- PyTorch 扩展中，**所有函数参数和返回值都使用 `torch::Tensor`**
- 这样可以直接返回 Python 对象，无需手动转换

## 3. 输入检查（`TORCH_CHECK`）

```cpp
TORCH_CHECK(a.sizes() == b.sizes(), "Input tensors must have the same shape");
```

- 在 C++ 层做运行时检查，失败时抛出清晰的 Python 异常

## 4. CPU/CUDA 分发

```cpp
torch::Tensor add(torch::Tensor a, torch::Tensor b) {
    if (a.is_cuda()) {
        return add_cuda(a, b);
    } else {
        return add_cpu(a, b);
    }
}
```

- 通过 `tensor.is_cuda()` 判断设备类型
- 统一入口自动路由到对应实现

## 5. PYBIND11_MODULE 宏——模块入口

```cpp
PYBIND11_MODULE(torch_add_cuda, m) {   // 模块名必须与 setup.py 中 CUDAExtension 的 name 一致
    m.doc() = "CUDA Add Operator Example";

    m.def("add", &add, "Element-wise add of two tensors",
          py::arg("a"),
          py::arg("b"));
}
```

- **模块名** `torch_add_cuda` 是 Python 端 `import torch_add_cuda` 的入口
- `m.def("add", &add, ...)` 将 C++ 函数导出为 Python 可调用函数
- `py::arg("a")` 为参数指定名称，Python 端可 `add(a=..., b=...)` 调用
- 第三个参数为 docstring

## 6. setup.py 中的模块名必须一致

```python
CUDAExtension(
    name='torch_add_cuda',          # ← 必须与 PYBIND11_MODULE 宏中的名字一致
    sources=['src/add_pybind.cpp', 'src/add_cuda.cu'],
    ...
)
```

## 整体调用链路

```
Python: import torch_add_cuda
         ↓
PYBIND11_MODULE 导出 add 函数
         ↓
Python: torch_add_cuda.add(a, b)
         ↓
add() → is_cuda()? → add_cuda() / add_cpu()
         ↓
返回 torch::Tensor（自动映射为 torch.Tensor）
```

## 相关源文件

| 文件 | 作用 |
|------|------|
| `src/add_pybind.cpp` | Pybind11 模块入口，定义 Python 可调用的 `add` 函数 |
| `include/add.h` | CUDA 实现的函数声明 |
| `src/add_cuda.cu` | CUDA kernel 实现 |
| `setup.py` | 构建配置，指定模块名和源文件 |
