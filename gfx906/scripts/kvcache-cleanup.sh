#!/bin/bash
# Delete HiCache file-tier pages (--hicache-storage-backend file) that were not
# used for KVCACHE_KEEP_DAYS days (default 14). The server refreshes a page
# file's mtime whenever it reads it, so age here means "last used". Deleting a
# page under a running server is safe: it is then a cache miss and recomputed.
#
#   gfx906/scripts/kvcache-cleanup.sh /path/to/kvcache-store
#   (run daily, e.g. from a systemd timer; see gfx906/README.md)
set -eu
DIR="${1:?usage: $0 <kvcache dir>}"
DAYS="${KVCACHE_KEEP_DAYS:-14}"
case "$DAYS" in ''|*[!0-9]*) echo "KVCACHE_KEEP_DAYS must be a whole number" >&2; exit 2;; esac
DIR="$(realpath -e -- "$DIR")"
[ -d "$DIR" ] && [ "$DIR" != / ] || { echo "not a cache directory: $DIR" >&2; exit 2; }
before=$(du -sb -- "$DIR" | cut -f1)
n=$(find "$DIR" -maxdepth 1 -type f -name '*.bin' -mmin +$((DAYS * 1440)) -print -delete | wc -l)
# Half-written temp files left by a crash (normal writes rename within seconds).
find "$DIR" -maxdepth 1 -type f -name '.*.tmp' -mmin +1440 -delete
after=$(du -sb -- "$DIR" | cut -f1)
echo "kvcache-cleanup: $DIR: removed $n page files unused for ${DAYS}+ days, $(( (before - after) / 1048576 )) MiB freed, $(( after / 1048576 )) MiB kept"
