"""sgl_kernel.kvcacheio for gfx906: the ops HiCache's "direct" io backend uses.

* get_device_accessible_ptr: the device address of registered (hipHostRegister)
  host memory, from hipHostGetDevicePointer. ROCm maps registered host memory at
  a device address distinct from the host one, and kernels that walk pointer
  tables (the QSA indexer host pool's token copy) need the device one. Also
  registered as torch.ops.sgl_kernel.get_device_accessible_ptr, which SGLang
  checks for.
* transfer_kv_direct / transfer_kv_all_layer_direct_lf_pf /
  transfer_kv_per_layer_direct_pf_lf: row copies between device and host
  buffers in torch (index_select / indexing, copy, index_copy_). Exact; one
  copy per layer. "lf" is a per-layer list of [tokens, ...] tensors, "pf" one
  host tensor [pages, layers, page_size, ...] per list of layers (the mamba
  state pool uses page_size 1).

Anything else stays a stub that raises.
"""

import ctypes

import torch

from sgl_kernel import _stub

_hip = None


def _hip_runtime():
    """The HIP runtime already loaded by torch (never a second copy)."""
    global _hip
    if _hip is None:
        path = None
        with open("/proc/self/maps") as maps:
            for line in maps:
                if "libamdhip64" in line:
                    path = line.split()[-1]
                    break
        if path is None:
            raise RuntimeError("kvcacheio shim: libamdhip64 is not loaded in this process")
        lib = ctypes.CDLL(path)
        lib.hipHostGetDevicePointer.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        lib.hipHostGetDevicePointer.restype = ctypes.c_int
        _hip = lib
    return _hip


def _device_accessible_ptr(tensor: torch.Tensor, device: int) -> int:
    host = tensor.data_ptr()
    if host == 0:
        return 0
    dev = ctypes.c_void_p()
    with torch.cuda.device(device):
        err = _hip_runtime().hipHostGetDevicePointer(ctypes.byref(dev), ctypes.c_void_p(host), 0)
    if err != 0:
        raise RuntimeError(
            f"hipHostGetDevicePointer failed ({err}) for host pointer {host:#x}: "
            "the tensor is not registered host memory"
        )
    return int(dev.value or 0)


_lib = torch.library.Library("sgl_kernel", "FRAGMENT")
_lib.define("get_device_accessible_ptr(Tensor tensor, int device) -> int")
_lib.impl("get_device_accessible_ptr", _device_accessible_ptr, "CompositeExplicitAutograd")


def get_device_accessible_ptr(tensor: torch.Tensor, device: int) -> int:
    return _device_accessible_ptr(tensor, device)


def _copy_rows(src: torch.Tensor, src_idx: torch.Tensor, dst: torch.Tensor, dst_idx: torch.Tensor) -> None:
    """dst[dst_idx] = src[src_idx] across devices; rows may be reshaped views."""
    rows = src.index_select(0, src_idx.to(src.device, torch.int64))
    if rows.device != dst.device:
        rows = rows.to(dst.device)
    dst.index_copy_(0, dst_idx.to(dst.device, torch.int64), rows.reshape((rows.shape[0],) + dst.shape[1:]))


def transfer_kv_direct(src_layers, dst_layers, src_indices, dst_indices, page_size):
    assert len(src_layers) == len(dst_layers)
    for src, dst in zip(src_layers, dst_layers):
        _copy_rows(src, src_indices, dst, dst_indices)


def _page_coords(idx: torch.Tensor, page_size: int):
    idx = idx.to("cpu", torch.int64)
    return idx // page_size, idx % page_size


def transfer_kv_all_layer_direct_lf_pf(src_ptrs, dst_ptrs, src_indices, dst_indices, page_size):
    """Per-layer device tensors [tokens, ...] -> page-first host tensor(s)
    [pages, layers, page_size, ...]; token index i sits at (i // page_size, i % page_size)."""
    layers = len(src_ptrs) // len(dst_ptrs)
    assert layers * len(dst_ptrs) == len(src_ptrs)
    pages, offsets = _page_coords(dst_indices, page_size)
    for j, dst in enumerate(dst_ptrs):
        assert dst.shape[1] == layers and dst.shape[2] == page_size, (tuple(dst.shape), layers, page_size)
        for layer in range(layers):
            src = src_ptrs[j * layers + layer]
            rows = src.index_select(0, src_indices.to(src.device, torch.int64)).to(dst.device)
            dst_layer = dst[:, layer]
            dst_layer[pages, offsets] = rows.reshape((rows.shape[0],) + tuple(dst_layer.shape[2:]))


def transfer_kv_per_layer_direct_pf_lf(src_ptrs, dst_ptrs, src_indices, dst_indices, layer_id, page_size):
    """Page-first host tensor(s) [pages, layers, page_size, ...] -> one layer's
    device tensor(s) [tokens, ...]."""
    assert len(src_ptrs) == len(dst_ptrs)
    pages, offsets = _page_coords(src_indices, page_size)
    for src, dst in zip(src_ptrs, dst_ptrs):
        assert src.shape[2] == page_size, (tuple(src.shape), page_size)
        rows = src[:, layer_id][pages, offsets].to(dst.device)
        dst.index_copy_(
            0, dst_indices.to(dst.device, torch.int64), rows.reshape((rows.shape[0],) + tuple(dst.shape[1:]))
        )


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _stub
