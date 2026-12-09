"""Two-rank all-reduce through pinned host memory for GPUs without P2P (gfx906).

RCCL without peer access takes ~50 us per decode-sized all-reduce on two
Radeon Pro VII; Qwen4-35B-A3B runs ~83 of them per decode step. This
communicator maps one shared-memory file into both TP ranks (hipHostRegister,
fine-grained), and a single graph-capturable kernel per call pushes the local
slice over PCIe, raises a flag and adds the peer's slice. See
``kernels/jit/csrc/distributed/host_allreduce_gfx906.cuh`` for the protocol.

Implements the subset of the custom all-reduce interface GroupCoordinator uses:
``disabled``, ``should_custom_ar``, ``custom_all_reduce``, ``capture``, ``close``.
Larger tensors (prefill) return False from ``should_custom_ar`` and stay on RCCL.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import uuid
from contextlib import contextmanager
from typing import Optional

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

logger = logging.getLogger(__name__)

_BLOCKS = 16
_SLICE_BYTES = 8192
_BUFFER_BYTES = 65536 + 2 * 2 * _BLOCKS * _SLICE_BYTES  # host_allreduce_gfx906.cuh
_MAX_BYTES = _BLOCKS * _SLICE_BYTES
_HIP_HOST_REGISTER_MAPPED = 0x2
# ~10 minutes at gfx906's 100 MHz wall clock: a hang guard, not a latency bound
# (a rank may legitimately wait while its peer JIT-compiles a kernel).
_TIMEOUT_TICKS = 600 * 100_000_000


def _hip() -> ctypes.CDLL:
    lib = ctypes.CDLL("libamdhip64.so")
    lib.hipHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    lib.hipHostRegister.restype = ctypes.c_int
    lib.hipHostUnregister.argtypes = [ctypes.c_void_p]
    lib.hipHostUnregister.restype = ctypes.c_int
    lib.hipHostGetDevicePointer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    lib.hipHostGetDevicePointer.restype = ctypes.c_int
    return lib


@cache_once
def _module(dtype: torch.dtype):
    args = make_cpp_args(dtype)
    return load_jit(
        "host_allreduce_gfx906",
        *args,
        cuda_files=["distributed/host_allreduce_gfx906.cuh"],
        cuda_wrappers=[("all_reduce", f"HostAllReduceGfx906<{args}>::run")],
    )


class HostStagedAllReduce:
    _SUPPORTED_DTYPES = (torch.float16, torch.float32)

    def __init__(self, group: ProcessGroup, device: torch.device) -> None:
        self.disabled = True
        self._IS_CAPTURING = False
        self.enable_register_for_capturing = False
        self.group = group
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self._path: Optional[str] = None
        self._map: Optional[mmap.mmap] = None
        self._host = 0
        self._dev = 0
        if self.world_size != 2:
            logger.info("[AR] host-staged all-reduce needs exactly 2 ranks; not used")
            return
        self.device = device if isinstance(device, torch.device) else torch.device(device)

        name = [f"/dev/shm/sglang-gfx906-ar-{uuid.uuid4().hex}" if self.rank == 0 else None]
        dist.broadcast_object_list(name, src=dist.get_global_rank(group, 0), group=group)
        self._path = name[0]
        if self.rank == 0:
            with open(self._path, "wb") as f:
                f.truncate(_BUFFER_BYTES)
        dist.barrier(group=group)
        fd = os.open(self._path, os.O_RDWR)
        try:
            self._map = mmap.mmap(fd, _BUFFER_BYTES, mmap.MAP_SHARED)
        finally:
            os.close(fd)
        buf = (ctypes.c_char * _BUFFER_BYTES).from_buffer(self._map)
        self._host = ctypes.addressof(buf)
        del buf  # the mapping stays; only the ctypes view goes
        if self.rank == 0:
            ctypes.memset(self._host, 0, _BUFFER_BYTES)

        hip = _hip()
        with torch.cuda.device(self.device):
            rc = hip.hipHostRegister(
                ctypes.c_void_p(self._host), _BUFFER_BYTES, _HIP_HOST_REGISTER_MAPPED
            )
            if rc != 0:
                raise RuntimeError(f"hipHostRegister failed: {rc}")
            dptr = ctypes.c_void_p()
            rc = hip.hipHostGetDevicePointer(ctypes.byref(dptr), ctypes.c_void_p(self._host), 0)
            if rc != 0:
                hip.hipHostUnregister(ctypes.c_void_p(self._host))
                raise RuntimeError(f"hipHostGetDevicePointer failed: {rc}")
            self._dev = int(dptr.value)
            self.counters = torch.zeros(_BLOCKS, dtype=torch.int32, device=self.device)
            for dt in self._SUPPORTED_DTYPES:
                _module(dt)  # compile before any graph capture
        dist.barrier(group=group)
        if self.rank == 1 and self._path:
            # Both ranks hold the mapping; the name is no longer needed.
            os.unlink(self._path)
        self.disabled = False

        # Self-test: catches a mapping that is not coherent across processes.
        x = torch.full((4096,), float(self.rank + 1), dtype=torch.float16, device=self.device)
        y = self.custom_all_reduce(x)
        torch.cuda.synchronize(self.device)
        if y is None or not torch.all(y == 3.0).item():
            self.disabled = True
            raise RuntimeError("host-staged all-reduce self-test failed")
        logger.info(
            "[AR] gfx906 host-staged all-reduce enabled (<= %d KiB, larger via RCCL)",
            _MAX_BYTES // 1024,
        )

    def should_custom_ar(self, inp: torch.Tensor) -> bool:
        if self.disabled or inp.dtype not in self._SUPPORTED_DTYPES or not inp.is_cuda:
            return False
        nbytes = inp.numel() * inp.element_size()
        return (
            0 < nbytes <= _MAX_BYTES
            and nbytes % (16 * _BLOCKS) == 0
            and inp.is_contiguous()
        )

    def custom_all_reduce(self, inp: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.should_custom_ar(inp):
            return None
        out = torch.empty_like(inp)
        _module(inp.dtype).all_reduce(
            inp.view(-1), out.view(-1), self._dev, self.counters, self.rank, _TIMEOUT_TICKS
        )
        return out

    @contextmanager
    def capture(self):
        # Nothing to register: inputs are copied into the host buffer.
        self._IS_CAPTURING = True
        try:
            yield
        finally:
            self._IS_CAPTURING = False

    def close(self) -> None:
        if self._host:
            try:
                torch.cuda.synchronize(self.device)
                _hip().hipHostUnregister(ctypes.c_void_p(self._host))
            except Exception:
                pass
            self._host = 0
        if self._map is not None:
            try:
                self._map.close()
            except BufferError:
                pass
            self._map = None
        if self.rank == 0 and self._path and os.path.exists(self._path):
            try:
                os.unlink(self._path)
            except OSError:
                pass
        self.disabled = True

    def __del__(self):
        self.close()
