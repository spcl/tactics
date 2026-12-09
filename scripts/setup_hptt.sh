#!/usr/bin/env bash
# Build HPTT (tensor transpose) into PREFIX, the HPTT_ROOT DaCe's HPTT environment reads (PREFIX/include,
# PREFIX/lib/libhptt.so). Without it DaCe refuses to lower a top-level TensorTranspose kernel to its pure loop.
#
# The commit is pinned, as in the bench's container images; the portable 'scalar' target runs on any CPU.
# Idempotent: an existing PREFIX/lib/libhptt.so is kept (CI caches PREFIX).
#
# Usage: scripts/setup_hptt.sh PREFIX
set -euo pipefail

# --help prints the leading comment block
usage() { awk 'NR==1{next} /^#/{sub(/^# ?/,"");print;next}{exit}' "$0"; exit "${1:-0}"; }

PREFIX=""
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage 0 ;;
    --) shift; break ;;
    -*) echo "unknown arg: $1" >&2; usage 1 ;;
    *)
      if [ -n "$PREFIX" ]; then echo "unknown arg: $1 (PREFIX already set to $PREFIX)" >&2; usage 1; fi
      PREFIX="$1"
      ;;
  esac
  shift
done
if [ $# -gt 0 ]; then echo "unknown arg: $1" >&2; usage 1; fi
if [ -z "$PREFIX" ]; then echo "usage: scripts/setup_hptt.sh PREFIX" >&2; exit 1; fi

# PREFIX becomes a directory tree the script creates and deletes beside: refuse the filesystem root and the empty
# string, and refuse when the canonical build directory would escape PREFIX's own parent (a `..` or `//` PREFIX).
PREFIX_REAL="$(realpath -m "$PREFIX")"
if [ -z "$PREFIX_REAL" ] || [ "$PREFIX_REAL" = "/" ]; then
  echo "refusing PREFIX '$PREFIX': must name a non-root directory" >&2; exit 1
fi
SRC_REAL="$(realpath -m "${PREFIX}.build")"
PARENT_REAL="$(dirname "$PREFIX_REAL")"
if [ "$PARENT_REAL" = "/" ]; then
  case "$SRC_REAL" in /*) ;; *) echo "refusing PREFIX '$PREFIX': build dir escapes /" >&2; exit 1 ;; esac
else
  case "$SRC_REAL" in "$PARENT_REAL"/*) ;; *) echo "refusing PREFIX '$PREFIX': build dir escapes $PARENT_REAL" >&2; exit 1 ;; esac
fi

REPO="https://github.com/springer13/hptt.git"
REF="942538649b51ff14403a0c73a35d9825eab2d7de"

if [ ! -e "$PREFIX/lib/libhptt.so" ]; then
    src="$PREFIX.build"  # on disk beside PREFIX: /tmp may be memory-backed
    rm -rf "$src"
    git init -q "$src"
    git -C "$src" fetch -q --depth 1 "$REPO" "$REF"
    git -C "$src" checkout -q FETCH_HEAD
    make -C "$src" scalar CXX=g++ CXX_FLAGS="-O3 -std=c++11 -DNDEBUG -fPIC" -j"$(nproc)" >&2
    mkdir -p "$PREFIX/include" "$PREFIX/lib"
    cp "$src"/include/*.h "$PREFIX/include/"
    cp "$src"/lib/libhptt.so "$PREFIX/lib/"
    rm -rf "$src"
fi
echo "HPTT_ROOT=$PREFIX"
