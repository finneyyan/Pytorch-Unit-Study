#!/usr/bin/env python3
"""
CUDA Add 算子测试脚本
"""

import torch
import time

# 导入自定义的 CUDA add 算子
import torch_add_cuda

def test_add():
    # 在 CPU 上创建输入张量
    a_cpu = torch.randn(1024, 1024)
    b_cpu = torch.randn(1024, 1024)

    print("=" * 60)
    print("CUDA Add 算子测试")
    print("=" * 60)

    # CPU 测试
    print("\n[CPU 测试]")
    start = time.time()
    c_cpu = torch_add_cuda.add(a_cpu, b_cpu)
    cpu_time = time.time() - start
    print(f"  Shape: {c_cpu.shape}")
    print(f"  Device: {c_cpu.device}")
    print(f"  Time: {cpu_time*1000:.3f} ms")

    # 验证结果
    expected = a_cpu + b_cpu
    assert torch.allclose(c_cpu, expected), "CPU 结果不正确!"
    print("  Result: PASS")

    # 检查 CUDA 是否可用
    if not torch.cuda.is_available():
        print("\n[CUDA 不可用，跳过 GPU 测试]")
        print("\n要启用 CUDA 测试，请安装带 CUDA 支持的 PyTorch:")
        print("  pip install torch --index-url https://download.pytorch.org/whl/cu121")
        return

    # CUDA 测试
    print("\n[CUDA 测试]")
    a_gpu = a_cpu.cuda()
    b_gpu = b_cpu.cuda()

    # 预热
    _ = torch_add_cuda.add(a_gpu, b_gpu)
    torch.cuda.synchronize()

    start = time.time()
    c_gpu = torch_add_cuda.add(a_gpu, b_gpu)
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    print(f"  Shape: {c_gpu.shape}")
    print(f"  Device: {c_gpu.device}")
    print(f"  Time: {gpu_time*1000:.3f} ms")

    # 验证结果
    c_gpu_cpu = c_gpu.cpu()
    assert torch.allclose(c_gpu_cpu, expected), "GPU 结果不正确!"
    print("  Result: PASS")

    # 与原生 PyTorch 性能对比
    print("\n[性能对比]")
    print(f"  原生 PyTorch (CUDA): ", end="")
    a_g = a_gpu.clone()
    b_g = b_gpu.clone()
    torch.cuda.synchronize()
    start = time.time()
    _ = a_g + b_g
    torch.cuda.synchronize()
    native_time = time.time() - start
    print(f"{native_time*1000:.3f} ms")

    print(f"  我们的 CUDA Add:      {gpu_time*1000:.3f} ms")

    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)


if __name__ == '__main__':
    test_add()
