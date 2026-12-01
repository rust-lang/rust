FROM fedora:45

RUN dnf install -y --setopt=install_weak_deps=False \
  bzip2 \
  ca-certificates \
  cmake \
  curl \
  file \
  gcc-c++ \
  gdb \
  git \
  glibc-devel.i686 \
  glibc-devel.x86_64 \
  glibc-static.i686 \
  glibc-static.x86_64 \
  libedit-devel \
  libstdc++-static \
  llvm \
  llvm-devel \
  make \
  ninja-build \
  nodejs \
  openssl-devel \
  perl \
  pkgconfig \
  procps-ng \
  python3 \
  sudo \
  xz \
  zlib-devel \
  # libgccjit dependencies
  flex \
  gmp-devel \
  libmpc-devel \
  mpfr-devel \
  # powershell dependencies
  dotnet-runtime-11.0 \
  icu \
  && dnf clean all

# Install powershell (universal package) so we can test x.ps1 on Linux
RUN rpm --nosignature --install \
  "https://github.com/PowerShell/PowerShell/releases/download/v7.7.0/powershell-7.7.0-1.azl4.x86_64.rpm"

COPY scripts/sccache.sh /scripts/
RUN sh /scripts/sccache.sh

# We are disabling CI LLVM since this builder is intentionally using a host
# LLVM, rather than the typical src/llvm-project LLVM.
ENV NO_DOWNLOAD_CI_LLVM="1"
ENV EXTERNAL_LLVM="1"

# Using llvm-link-shared due to libffi issues -- see #34486
ENV RUST_CONFIGURE_ARGS="--build=x86_64-unknown-linux-gnu \
      --set target.i686-unknown-linux-gnu.cc=gcc \
      --llvm-root=/usr/lib64/llvm23 \
      --enable-llvm-link-shared \
      --set rust.randomize-layout=true \
      --set rust.thin-lto-import-instr-limit=10"

COPY scripts/shared.sh /scripts/

COPY scripts/x86_64-gnu-llvm.sh /scripts/
COPY scripts/x86_64-gnu-llvm2.sh /scripts/
COPY scripts/x86_64-gnu-llvm3.sh /scripts/
COPY scripts/stage_2_test_set1.sh /scripts/
COPY scripts/stage_2_test_set2.sh /scripts/

ENV SCRIPT="Must specify DOCKER_SCRIPT for this image"
