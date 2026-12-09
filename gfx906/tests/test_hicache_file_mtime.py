"""HiCacheFile LRU touch refreshes the file mtime (gfx906 fork change), so the
LRU order survives a restart and gfx906/scripts/kvcache-cleanup.sh deletes
pages by "last used", not "first written". CPU only.
    PYTHONPATH=python python gfx906/tests/test_hicache_file_mtime.py"""
import os
import sys
import tempfile
import time

from sglang.srt.mem_cache.storage.file.lru_file_evictor import LRUFileEvictor

ok = True
with tempfile.TemporaryDirectory() as d:
    old = time.time() - 20 * 86400
    for k in ("a_0_2", "b_0_2", "c_1_2"):  # c belongs to the other rank
        p = os.path.join(d, k + ".bin")
        open(p, "wb").write(b"x" * 64)
        os.utime(p, (old, old))
    ev = LRUFileEvictor(d, owned_suffixes=("_0_2",), tp_rank=0, extra_config={"max_size": "1M"})
    ev.touch("b_0_2", os.path.join(d, "b_0_2.bin"))
    ev.touch("c_1_2", os.path.join(d, "c_1_2.bin"))
    age = lambda k: time.time() - os.stat(os.path.join(d, k + ".bin")).st_mtime
    ok &= age("b_0_2") < 60          # read -> refreshed
    ok &= age("a_0_2") > 19 * 86400  # untouched -> unchanged
    ok &= age("c_1_2") > 19 * 86400  # other rank's file -> not ours to touch
    ok &= list(ev._lru)[-1] == "b_0_2"
    # restart: the scan orders by mtime, so b stays most recent
    ev2 = LRUFileEvictor(d, owned_suffixes=("_0_2",), tp_rank=0, extra_config={"max_size": "1M"})
    ok &= list(ev2._lru) == ["a_0_2", "b_0_2"]
    # a touch on a file deleted behind the server's back is harmless
    os.remove(os.path.join(d, "a_0_2.bin"))
    ev2.touch("a_0_2", os.path.join(d, "a_0_2.bin"))
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
