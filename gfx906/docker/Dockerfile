# Runtime base for the ROCm 10.2 / torch 2.15 gfx906 stack (glibc 2.43).
# The venv, ROCm tree and models are bind-mounted (see scripts/in-container.sh).
# gcc/g++ + libc6-dev: Triton builds its HIP launcher stub and SGLang JIT-compiles its HIP C++ kernels
# (clang++ from the ROCm tree needs the libstdc++ headers). libssl-dev: the HiCache
# page-hash extension (hicache_hash_cpp_v2) is JIT-built against OpenSSL.
FROM ubuntu:26.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      libgomp1 libnuma1 libelf1t64 libdrm2 libdrm-amdgpu1 zlib1g libzstd1 libtinfo6 \
      libatomic1 libgcc-s1 ca-certificates procps \
      gcc g++ libc6-dev libssl-dev \
 && rm -rf /var/lib/apt/lists/*
