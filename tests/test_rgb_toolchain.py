"""Check how the RGB session selects its native CUDA compiler."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lite_raster import px2
from lite_raster._rgb import _toolchain
from lite_raster._rgb import fast_session


class RGBToolchainTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.versions = {}
        for version in ("11.8", "12.8", "12.9", "13.2"):
            path = self.root / f"cuda-{version}" / "bin" / "nvcc"
            path.parent.mkdir(parents=True)
            path.touch()
            path.chmod(0o755)
            self.versions[str(path)] = f"Cuda compilation tools, release {version}, V{version}.0".encode()
        self.old = self.root / "cuda-11.8"
        self.environment = {"PATH": str(self.old / "bin"), "CUDA_HOME": str(self.old)}
        for patcher in (
            patch.object(_toolchain, "_SYSTEM_CUDA_DIR", self.root),
            patch.object(_toolchain, "_version", side_effect=self.versions.__getitem__),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_skips_old_default_and_newer_incompatible_toolkit(self):
        with patch.dict(os.environ, self.environment, clear=True):
            self.assertEqual(_toolchain.rgb_compiler(), str(self.root / "cuda-12.9/bin/nvcc"))

    def test_honors_compatible_explicit_compiler(self):
        selected = str(self.root / "cuda-12.8/bin/nvcc")
        with patch.dict(os.environ, {**self.environment, "LITE_RASTER_NVCC": selected}, clear=True):
            self.assertEqual(_toolchain.rgb_compiler(), selected)

    def test_explains_explicit_incompatible_compiler(self):
        with patch.dict(os.environ, {**self.environment, "LITE_RASTER_NVCC": str(self.old / "bin/nvcc")}, clear=True):
            with self.assertRaisesRegex(ValueError, r"LITE_RASTER_NVCC=.*11\.8"):
                _toolchain.rgb_compiler()

    def test_all_rgb_libraries_use_the_same_compiler(self):
        compiler = str(self.root / "cuda-12.8/bin/nvcc")
        with patch.object(fast_session, "compiled_path", side_effect=lambda source, cc, **kw: source) as cuda, \
                patch.object(fast_session, "library", return_value="vmm_allocator") as vmm, \
                patch.object(fast_session, "host_extension") as host:
            fast_session._extension.__wrapped__(89, compiler)
        self.assertEqual(cuda.call_count, 4)
        self.assertTrue(all(call.kwargs["nvcc"] == compiler for call in cuda.call_args_list))
        vmm.assert_called_once_with(compiler)
        self.assertIn("vmm_allocator", host.call_args.args[2])
        self.assertEqual(host.call_args.kwargs["nvcc"], compiler)

    def test_px2_resolves_compiler_once_for_an_architecture(self):
        px2._extension.cache_clear()
        self.addCleanup(px2._extension.cache_clear)
        with patch.dict(os.environ, self.environment, clear=True), \
                patch.object(px2, "_compiler", wraps=px2._compiler) as compiler, \
                patch.object(px2, "compiled_path", side_effect=lambda source, cc, **kw: source), \
                patch.object(px2, "host_extension") as host:
            extension = px2._extension(89)
            self.assertIs(extension, px2._extension(89))
        compiler.assert_called_once_with()
        self.assertEqual(host.call_args.kwargs["nvcc"], str(self.old / "bin/nvcc"))

    def test_px2_accepts_explicit_cuda_13_without_changing_session(self):
        selected = str(self.root / "cuda-13.2/bin/nvcc")
        with patch.dict(os.environ, {"LITE_RASTER_NVCC": selected}, clear=True), \
                patch.object(px2, "compiled_path") as cuda, patch.object(px2, "host_extension") as host:
            px2._extension.__wrapped__(89)
            with self.assertRaisesRegex(ValueError, r"13\.2"):
                _toolchain.rgb_compiler()
        self.assertEqual(cuda.call_count, 3)
        self.assertTrue(all(call.kwargs["nvcc"] == selected for call in cuda.call_args_list))
        self.assertEqual(host.call_args.kwargs["nvcc"], selected)
