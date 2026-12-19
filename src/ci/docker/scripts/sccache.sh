#!/bin/sh

# ignore-tidy-file-linelength

set -ex

SCCACHE_VERSION="0.20.1"
SCCACHE_DATE="2026-12-01"
# looks like not set here?
MIRRORS_BASE="${MIRRORS_BASE:-https://ci-mirrors.rust-lang.org/rustc}"

case "$(uname -m)" in
    x86_64)
        target="x86_64-unknown-linux-musl"
        ;;
    aarch64)
        target="aarch64-unknown-linux-musl"
        ;;
    *)
        echo "unsupported architecture: $(uname -m)"
        exit 1
esac

mkdir -p /usr/local/bin
archive="sccache-v${SCCACHE_VERSION}-${target}.tar.gz"
#curl -fLo "/tmp/${archive}" "${MIRRORS_BASE}/${SCCACHE_DATE}-${archive}"
curl -fLo "/tmp/${archive}" \
    "https://github.com/mozilla/sccache/releases/download/v${SCCACHE_VERSION}/${archive}"
tar -xzf "/tmp/${archive}" -C /usr/local/bin --strip-components=1 \
    "sccache-v${SCCACHE_VERSION}-${target}/sccache"
chmod +x /usr/local/bin/sccache
rm -f "/tmp/${archive}"
