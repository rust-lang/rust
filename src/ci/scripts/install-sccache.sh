#!/bin/bash
# This script installs sccache on the local machine. Note that we don't install
# sccache on Linux since it's installed elsewhere through all the containers.

set -euo pipefail
IFS=$'\n\t'

SCCACHE_VERSION="0.20.1"
SCCACHE_DATE="2026-12-01"

source "$(cd "$(dirname "$0")" && pwd)/../shared.sh"

if isMacOS; then
    target="x86_64-apple-darwin"
    archive="sccache-v${SCCACHE_VERSION}-${target}.tar.gz"

#   curl -fLo "/tmp/${archive}" "${MIRRORS_BASE}/${SCCACHE_DATE}-${archive}"
    curl -fLo "/tmp/${archive}" \
        "https://github.com/mozilla/sccache/releases/download/v${SCCACHE_VERSION}/${archive}"
    tar -xzf "/tmp/${archive}" -C /tmp "sccache-v${SCCACHE_VERSION}-${target}/sccache"
    install -m 755 "/tmp/sccache-v${SCCACHE_VERSION}-${target}/sccache" /usr/local/bin/sccache
    rm -rf "/tmp/${archive}" "/tmp/sccache-v${SCCACHE_VERSION}-${target}"

elif isWindows; then
    target="x86_64-pc-windows-msvc"
    archive="sccache-v${SCCACHE_VERSION}-${target}.zip"

    mkdir -p sccache
#   curl -fLo "sccache/${archive}" "${MIRRORS_BASE}/${SCCACHE_DATE}-${archive}"
    curl -fLo "sccache/${archive}" \
        "https://github.com/mozilla/sccache/releases/download/v${SCCACHE_VERSION}/${archive}"
    unzip -jo "sccache/${archive}" "*/sccache.exe" -d sccache
    rm -f "sccache/${archive}"
    ciCommandAddPath "$(cygpath -m "$(pwd)/sccache")"
fi

# FIXME: we should probably install sccache outside the containers and then
# mount it inside the containers so we can centralize all installation here.
