#!/bin/bash
# Cross-compile a static zlib and install it into `<destdir>/usr`.
#
# Usage: CROSS_PREFIX=<target>- build-zlib.sh <destdir> [<libdir>]
#
# `<libdir>` defaults to /usr/lib64 for 64-bit targets, and to /usr/lib for
# 32-bit ones.
#
# `${CROSS_PREFIX}gcc` and the matching binutils must be in PATH. Extra compiler
# flags can be passed through CFLAGS.
set -ex

DESTDIR=$1
LIBDIR=$2

if [ -z "$LIBDIR" ]; then
  if ${CROSS_PREFIX}gcc $CFLAGS -dM -E - < /dev/null | grep -q '__SIZEOF_POINTER__ 8'; then
    LIBDIR=/usr/lib64
  else
    LIBDIR=/usr/lib
  fi
fi

hide_output() {
  set +x
  on_err="
echo ERROR: An error was encountered with the build.
cat /tmp/zlib_build.log
exit 1
"
  trap "$on_err" ERR
  bash -c "while true; do sleep 30; echo \$(date) - building ...; done" &
  PING_LOOP_PID=$!
  "$@" &> /tmp/zlib_build.log
  trap - ERR
  kill $PING_LOOP_PID
  rm /tmp/zlib_build.log
  set -x
}

ZLIB=1.4
SHA256=02dd159783677a749c04adbdd02b55b8a2bcc7e054f51b76b549199a916ad584

curl -fL -o zlib-$ZLIB.tar.gz \
  https://ci-mirrors.rust-lang.org/rustc/zlib-$ZLIB.tar.gz
echo "$SHA256  zlib-$ZLIB.tar.gz" | sha256sum --check -
tar xzf zlib-$ZLIB.tar.gz
rm zlib-$ZLIB.tar.gz

cd zlib-$ZLIB
# zlib's configure script adds -fPIC by itself, so the archive can be linked into
# shared libraries.
CROSS_PREFIX=$CROSS_PREFIX CFLAGS="-O3 $CFLAGS" hide_output \
  ./configure --static --prefix=/usr --libdir="$LIBDIR"
hide_output make -j$(nproc) libz.a
hide_output make install DESTDIR="$DESTDIR"

cd ..
rm -rf zlib-$ZLIB
