# CUDA算子迁移到cuDNN/CUTLASS指南

## 背景

当前项目实现了一个简单的element-wise add算子 (`src/add_cuda.cu:6-11`)，使用自定义CUDA kernel。对于这类操作，可以考虑使用cuDNN/CUTLASS提供的优化库。

## 迁移方案

### 方案一：使用cuDNN

cuDNN提供高效的深度学习基础算子，但对于element-wise add这类操作，通常**不需要**使用cuDNN，因为：

1. **Element-wise操作**受益于CUDA的融合内核(fused kernel)优化
2. PyTorch的`torch.add`已经高度优化
3. cuDNN更适合卷积、矩阵乘法等复杂操作

**适用场景**：如果add操作后需要紧接着卷积或其他cuDNN算子，可以利用cuDNN的融合能力。

### 方案二：使用CUTLASS

CUTLASS主要面向**GEMM（矩阵乘法）**类操作，不适合element-wise add。

**适用场景**：
- 矩阵乘法优化
- 卷积操作优化
- 需要细粒度控制TF32/FP8等特殊数据格式时

## cuDNN 调用方式（以Conv为例）

```cpp
#include <cudnn.h>

// 创建句柄
cudnnHandle_t handle;
cudnnCreate(&handle);

// 描述符
cudnnTensorDescriptor_t input_desc, output_desc;
cudnnFilterDescriptor_t filter_desc;
cudnnConvolutionDescriptor_t conv_desc;

cudnnSetTensor4dDescriptor(input_desc, CUDNN_NCHW, CUDNN_DATA_FLOAT, N, C, H, W);
cudnnSetFilter4dDescriptor(filter_desc, CUDNN_DATA_FLOAT, CUDNN_NCHW, K, C, R, S);
cudnnSetConvolution2dDescriptor(conv_desc, pad_h, pad_w, stride_h, stride_w,
    dilation_h, dilation_w, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT);

// 执行
cudnnConvolutionForward(handle,
    &alpha, input_desc, input_data,
    filter_desc, filter_data,
    conv_desc, CUDNN_CONVOLUTION_FWD_ALGO_DEFAULT,
    workspace, workspace_size,
    &beta, output_desc, output_data);

// 清理
cudnnDestroy(handle);
```

### PyTorch 中使用 cuDNN

PyTorch 已封装 cuDNN，直接调用即可：

```python
import torch

# PyTorch 自动使用 cuDNN 进行卷积
output = torch.nn.functional.conv2d(input, weight, bias=None,
                                    stride=1, padding=0, dilation=1)
```

## CUTLASS 调用方式（以Conv为例）

CUTLASS 通过模板调用，更偏向编译时配置：

```cpp
#include <cutlass/conv/convolution.h>

// 使用 CUTLASS 的 device-level conv2d 操作
using Conv2d = cutlass::conv::device::Conv2d;
using Conv2dDesc = cutlass::conv::Conv2dDescription;
using Element = float;
using Layout = cutlass::layout::TensorNHWC;

// 配置并执行
Conv2d conv;
Conv2dDesc desc(/* 输入输出配置 */);
conv.execute(params);
```

## 总结建议

### Add 算子
- **推荐继续使用自定义kernel**或直接使用`torch.add`
- cuDNN/CUTLASS的优势在于复杂算子融合和特定硬件优化
- 除非是高性能矩阵运算场景，否则迁移收益有限

### Conv 算子

| 调用方式 | 难度 | 适用场景 |
|---|---|---|
| **PyTorch F.conv2d** | 低 | 大部分深度学习场景，PyTorch自动选择最优后端 |
| **cuDNN C API** | 高（需手动管理描述符和内存） | 追求极致性能、深度定制 |
| **CUTLASS** | 高（模板配置复杂） | 定制化 GEMM/Conv 优化（TF32/FP8等特殊格式） |

**推荐**：如果不是做底层算子开发，直接用 PyTorch 的 `conv2d` 是最优解。
