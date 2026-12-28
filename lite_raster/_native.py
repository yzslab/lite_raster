"""Build host extensions against the same cached CUDA libraries as Python."""
import functools
import hashlib
import importlib.util
import os
from pathlib import Path
import sysconfig

import torch

from ._toolchain import HERE, _compiler, _publish, _version


@functools.lru_cache(None)
def host_extension(name, cc, libraries, headers=(), defines=(), *, source_dir=HERE, link_flags=(), nvcc=None):
    cuda = Path(nvcc or _compiler()).parents[1]
    torch_root = Path(torch.__file__).resolve().parent
    host = Path(os.getenv("LITE_RASTER_CXX") or os.getenv("CXX") or os.getenv("NVCC_CCBIN") or "c++")
    if host.is_dir():
        host = host / "g++"
    source = source_dir / (name + ".cpp")
    command = [str(host), "-std=c++17", "-O3", "-shared", "-fPIC", "-fvisibility=hidden",
               f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}"]
    command.extend(defines)
    for abi_key in ("COMPILER_TYPE", "STDLIB", "BUILD_ABI"):
        value = getattr(torch._C, "_PYBIND11_" + abi_key, None)
        if value:
            command.append(f'-DPYBIND11_{abi_key}="{value}"')
    command += [f"-I{torch_root}/include", f"-I{cuda}/include", "-I" + sysconfig.get_path("include"),
                str(source), f"-L{libraries[0].parent}", "-Wl,-rpath,$ORIGIN",
                *(f"-l:{path.name}" for path in libraries),
                f"-L{torch_root}/lib", "-ltorch_python", "-ltorch_cpu", "-lc10_cuda", "-lc10",
                f"-L{cuda}/lib64", "-lcudart", f"-Wl,-rpath,{cuda}/lib64"]
    command.extend(link_flags)
    digest = hashlib.sha256(_version(str(host)))
    digest.update(source.read_bytes())
    for header in headers:
        digest.update((source_dir / header).read_bytes())
    digest.update(repr((command, torch.__version__, torch.version.cuda, sysconfig.get_config_var("SOABI"))).encode())
    target = libraries[0].parent / f"{name}_sm{cc}_{digest.hexdigest()[:24]}.so"
    _publish(target, command)
    spec = importlib.util.spec_from_file_location("_lite_raster_" + name, target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
