"""A stream-aware PyTorch memory pool backed by the shared compression allocator."""

import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path

import torch

from ._toolchain import HERE, _compiler, _publish, _version


@lru_cache(None)
def library(nvcc):
    cuda = Path(nvcc).parents[1]
    host = Path(os.environ.get("LITE_RASTER_CXX") or os.environ.get("CXX") or os.environ.get("NVCC_CCBIN") or "c++")
    if host.is_dir():
        host /= "g++"
    source = HERE / "vmm_allocator.cpp"
    command = [str(host), "-std=c++17", "-O3", "-fPIC", "-shared", "-pthread",
               "-I" + str(cuda / "include"), str(source), "-L" + str(cuda / "lib64"),
               "-lcudart", "-l:libcuda.so.1", "-Wl,-rpath," + str(cuda / "lib64")]
    digest = hashlib.sha256(_version(str(host)))
    for path in (source, source.with_suffix(".h"), cuda / "include/cuda.h"):
        digest.update(path.read_bytes())
    digest.update(repr([part for part in command if part != str(source)]).encode())
    cache = Path(os.environ.get("LITE_RASTER_CACHE_DIR") or
                 Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "lite_raster").absolute()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"vmm_allocator_{digest.hexdigest()[:24]}.so"
    _publish(target, command)
    return target


@lru_cache(None)
def _pool_resources(device):
    if not hasattr(torch.cuda, "MemPool") or torch.cuda.get_device_capability(device)[0] < 8:
        return None
    path = str(library(_compiler()))
    native = ctypes.CDLL(path)
    available = native.lite_raster_vmm_available
    available.argtypes = [ctypes.c_int]
    available.restype = ctypes.c_int
    if not available(device):
        return None
    allocator = torch.cuda.memory.CUDAPluggableAllocator(path, "lite_raster_vmm_allocate", "lite_raster_vmm_free")
    # The PyTorch 2.7 MemPool holds a raw pointer to its allocator.
    return allocator, native, torch.cuda.MemPool(allocator.allocator())


def _pool(device):
    resources = _pool_resources(device)
    return resources[-1] if resources is not None else None


def zeros_like_storage(xy, size):
    if not size or os.environ.get("LITE_RASTER_DISABLE_VMM_COMPRESSION") == "1":
        return xy.new_zeros(size)
    with torch.cuda.device(xy.device):
        if torch.cuda.is_current_stream_capturing():
            return xy.new_zeros(size)
        pool = _pool(xy.device.index)
        if pool is None:
            return xy.new_zeros(size)
        # Round nearby sizes to one reusable segment. Clear only the
        # requested range so rounding adds no memory traffic.
        granularity = 1 << max(18, size.bit_length() - 3)
        rounded = (size + granularity - 1) // granularity * granularity
        with torch.cuda.use_mem_pool(pool, device=xy.device):
            return xy.new_empty(rounded)[:size].zero_()
