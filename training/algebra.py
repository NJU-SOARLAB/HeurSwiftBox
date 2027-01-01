"""Blocked CPU and optional CUDA matrix helpers for offline training.
The feature cache is fp16. Inner products and outputs use float32.
"""

import numpy as np


def dot(a, b, transpose=False):
    if isinstance(a, np.ndarray):
        # Large inputs can exceed 10 GiB each. Never expand the complete
        # feature cache to float32, even for X.T @ X. Accumulate outer blocks.
        block = 4096
        if transpose:
            if a.shape[0] != b.shape[0]:
                raise ValueError("matrix dimensions disagree")
            out = np.zeros((a.shape[1], b.shape[1]), np.float32)
            for first in range(0, a.shape[0], block):
                sl = slice(first, first + block)
                x = np.asarray(a[sl], np.float32)
                y = x if a is b else np.asarray(b[sl], np.float32)
                out += x.T @ y
            return out
        short = np.asarray(b, np.float32)
        out = np.empty((a.shape[0], b.shape[1]), np.float32)
        for first in range(0, a.shape[0], block):
            sl = slice(first, first + block)
            np.matmul(np.asarray(a[sl], np.float32), short, out=out[sl])
        return out
    import cupy as cp
    from cupy.cuda import cublas, runtime

    a = cp.ascontiguousarray(a, dtype=cp.float16)
    b = cp.ascontiguousarray(b, dtype=cp.float16)
    m = b.shape[1]
    n = a.shape[1] if transpose else a.shape[0]
    k = b.shape[0]
    assert k == (a.shape[0] if transpose else a.shape[1])
    c = cp.empty((n, m), cp.float32)
    alpha, beta = np.asarray(1, np.float32), np.asarray(0, np.float32)
    at = cublas.CUBLAS_OP_T if transpose else cublas.CUBLAS_OP_N
    cublas.gemmEx(
        cp.cuda.device.get_cublas_handle(),
        cublas.CUBLAS_OP_N,
        at,
        m,
        n,
        k,
        alpha.ctypes.data,
        b.data.ptr,
        runtime.CUDA_R_16F,
        m,
        a.data.ptr,
        runtime.CUDA_R_16F,
        a.shape[1],
        beta.ctypes.data,
        c.data.ptr,
        runtime.CUDA_R_32F,
        m,
        cublas.CUBLAS_COMPUTE_32F,
        cublas.CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    )
    return c
