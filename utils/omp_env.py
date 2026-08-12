"""训练进程的 OpenMP 运行时配置。必须在首次 import torch 之前调用。"""
from __future__ import annotations

import os


def configure_omp() -> None:
    """关闭 OpenMP worker 的自旋等待。

    PyTorch 的 ATen 并行后端是 Intel OpenMP（torch/lib/libiomp5md.dll），其
    KMP_BLOCKTIME 默认 200ms：worker 干完一个并行区域后会先自旋等待 200ms 才
    真正挂起，且计时在每次被新的并行区域放开时重置。本项目的 Part C 是
    192 条公式 × 多折背靠背评估，算子间隔只有几十微秒，那个计时器永远走不到
    头，于是 worker 全程自旋。自旋线程在调度器眼里与真在计算的线程无异，既
    计入 100% 占用，又和真正干活的线程抢功耗与散热预算。

    13490（16 逻辑处理器）M15 单步训练实测，三对重复：
        默认           12.33 / 12.17 / 12.84 s/步，cpu/wall 14.07 / 14.10 / 13.91
        BLOCKTIME=0    10.25 / 10.62 / 10.25 s/步，cpu/wall  5.12 /  5.02 /  5.21
    即约 9 个逻辑处理器在纯自旋，关掉后反而快 17%。

    这是纯调度开关，不影响任何计算结果。

    setdefault 而非直接赋值：显式传入的环境变量优先，便于做对照测试。
    """
    # libiomp 在 DLL 载入（首次 import torch）时读取该变量，之后再设无效。
    os.environ.setdefault("KMP_BLOCKTIME", "0")
