"""read_rows_streamed: exact rows, any order of runs, and no page cache left behind.

CPU only: HIP_VISIBLE_DEVICES= PYTHONPATH=python python gfx906/tests/test_ple_file_stream.py
"""
import ctypes
import mmap
import os
import tempfile
import unittest

import torch

from sglang.srt.models.qwen4_exp_ple_table import read_rows_streamed

ROW = 256
ROWS = 4096  # 1 MiB file


def resident_pages(path):
    """Pages of ``path`` in the page cache: mincore(2) on a fresh read-only mapping."""
    size = os.path.getsize(path)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                          ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), "mmap")
        try:
            vec = ctypes.create_string_buffer((size + 4095) // 4096)
            if libc.mincore(addr, size, vec) != 0:
                raise OSError(ctypes.get_errno(), "mincore")
            return sum(b & 1 for b in vec.raw)
        finally:
            libc.munmap(addr, size)
    finally:
        os.close(fd)


class StreamedRows(unittest.TestCase):
    def setUp(self):
        fd, self.path = tempfile.mkstemp(dir=os.environ.get("TEST_DIR", "/var/tmp"))
        os.close(fd)
        g = torch.Generator().manual_seed(0)
        self.table = torch.randint(0, 256, (ROWS, ROW), dtype=torch.uint8, generator=g)
        with open(self.path, "wb") as f:
            f.write(self.table.numpy().tobytes())
            f.flush()
            os.fsync(f.fileno())
        self.fd = os.open(self.path, os.O_RDONLY)
        os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)

    def tearDown(self):
        os.close(self.fd)
        os.unlink(self.path)

    def check(self, rows):
        rows = torch.tensor(rows, dtype=torch.int64).unique(sorted=True)
        out = torch.full((rows.numel(), ROW), 7, dtype=torch.uint8)
        read_rows_streamed(self.fd, rows, ROW, out)
        self.assertTrue(torch.equal(out, self.table[rows]))
        self.assertEqual(resident_pages(self.path), 0, "pages left in the page cache")

    def test_residency_check_sees_cached_pages(self):
        os.pread(self.fd, 64 * 1024, 0)  # a plain buffered read leaves pages behind
        self.assertGreater(resident_pages(self.path), 0)

    def test_single_rows(self):
        self.check([0, 5, 17, 999, ROWS - 1])

    def test_adjacent_runs_cross_pages(self):
        self.check(list(range(10, 40)) + list(range(100, 101)) + list(range(ROWS - 20, ROWS)))

    def test_random_many(self):
        g = torch.Generator().manual_seed(1)
        self.check(torch.randint(0, ROWS, (3000,), generator=g).tolist())

    def test_empty(self):
        out = torch.empty((0, ROW), dtype=torch.uint8)
        read_rows_streamed(self.fd, torch.empty(0, dtype=torch.int64), ROW, out)

    def test_bad_output(self):
        with self.assertRaises(ValueError):
            read_rows_streamed(self.fd, torch.tensor([1, 2]), ROW, torch.empty((3, ROW), dtype=torch.uint8))


if __name__ == "__main__":
    unittest.main(verbosity=2)
