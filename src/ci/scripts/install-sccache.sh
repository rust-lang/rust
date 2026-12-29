#!/bin/bash
# This script installs sccache on the local machine. Note that we don't install
# sccache on Linux since it's installed elsewhere through all the containers.

set -euo pipefail
IFS=$'\n\t'

source "$(cd "$(dirname "$0")" && pwd)/../shared.sh"

if isMacOS; then
    curl -fL "${MIRRORS_BASE}/sccache-v0.10.0-aarch64-apple-darwin.tar.gz" \
        | tar -xz -C /usr/local/bin --strip-components=1 \
            sccache-v0.10.0-aarch64-apple-darwin/sccache
    chmod +x /usr/local/bin/sccache
    /usr/local/bin/sccache --version
elif isWindows; then
    mkdir -p sccache
    curl -fo sccache/sccache.exe \
      "${MIRRORS_BASE}/2025-02-24-sccache-v0.10.0-x86_64-pc-windows-msvc.exe"
    ciCommandAddPath "$(cygpath -m "$(pwd)/sccache")"
fi

# FIXME: we should probably install sccache outside the containers and then
# mount it inside the containers so we can centralize all installation here.
