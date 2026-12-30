#!/bin/bash
# By default, the Windows ntdll loader starts a pool of threads to load DLLs in parallel.
# This is a problem for our debuginfo tests because it's possible for a this pool to start
# very slowly, and deliver a create-thread event to cdb while we are resuming from a breakpoint,
# which will cause cdb to stop at the breakpoint again.
#
# So as a mitigation for this problem which is arguably a bug in cdb, we are disabling
# parallel DLL loading. We do this by setting a registry key that tells Windows to set
# MaxLoaderThreads to 1 for all executables called a.exe, which is the name of every
# program compiletest emits on Windows to keep paths short.

set -euo pipefail
IFS=$'\n\t'

source "$(cd "$(dirname "$0")" && pwd)/../shared.sh"

if isWindows; then
    key='HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Image File Execution Options\a.exe'
    # MSYS2_ARG_CONV_EXCL keeps bash from rewriting the / options as if they are paths
    MSYS2_ARG_CONV_EXCL='*' reg add "$key" /v MaxLoaderThreads /t REG_DWORD /d 1 /f
    MSYS2_ARG_CONV_EXCL='*' reg query "$key" /v MaxLoaderThreads
fi
