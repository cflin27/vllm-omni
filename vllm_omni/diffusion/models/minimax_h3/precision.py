# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import threading
from collections.abc import Iterator
from contextlib import contextmanager

import torch

_precision_lock = threading.Lock()


@contextmanager
def fp32_math(device: torch.device) -> Iterator[None]:
    """Keep the strict math settings local to an high-precision H3 call."""
    # Backend flags are shared by concurrent calls within a worker.
    with _precision_lock, torch.autocast(device_type=device.type, enabled=False):
        if device.type == "cuda":
            precision = torch.get_float32_matmul_precision()
            conv_tf32 = torch.backends.cudnn.allow_tf32
            try:
                torch.set_float32_matmul_precision("highest")
                torch.backends.cudnn.allow_tf32 = False
                yield
            finally:
                torch.backends.cudnn.allow_tf32 = conv_tf32
                torch.set_float32_matmul_precision(precision)
        elif device.type == "npu":
            matmul, conv = torch.npu.matmul, torch.npu.conv
            matmul_hf32, conv_hf32 = matmul.allow_hf32, conv.allow_hf32
            try:
                matmul.allow_hf32 = conv.allow_hf32 = False
                yield
            finally:
                matmul.allow_hf32, conv.allow_hf32 = matmul_hf32, conv_hf32
        else:
            yield
