#!/bin/bash
# ignore-tidy-file-linelength

set -u
IFS=$'\n\t'

INTERVAL="${1:-30}"
CIT_DIR=""

find_cit_dir() {
    if [[ -z "${CIT_DIR}" || ! -d "${CIT_DIR}" ]]; then
        CIT_DIR="$(find build -maxdepth 8 -type d -name cit 2>/dev/null | head -n 1)"
    fi
}

sample() {
    echo "time: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "loadavg: $(sysctl -n vm.loadavg)"
    echo "swap: $(sysctl -n vm.swapusage)"
    echo "pressure_level: $(sysctl -n kern.memorystatus_vm_pressure_level)"
    memory_pressure -Q 2>&1 | grep -i 'free percentage'
    vm_stat | grep -E 'free|active|inactive|wired|compressor|Pageins|Pageouts|Swapins|Swapouts|Compressions|Decompressions'
    df -h / | tail -n 1
    ps -Axo rss=,pid=,comm= -m | head -n 5

    iface="$(route -n get default 2>/dev/null | awk '/interface:/{print $2}')"
    netstat -ib -I "${iface:-en0}" | awk -v i="${iface:-en0}" 'NR>1 && $3 ~ /^<Link/ {print "net " i " rx_bytes=" $(NF-4) " tx_bytes=" $(NF-1); exit}'

    find_cit_dir
    if [[ -n "${CIT_DIR}" ]]; then
        echo "cit_dir: ${CIT_DIR}"
        echo "cit_du_kb: $(du -sk "${CIT_DIR}" 2>/dev/null | cut -f1)"
        echo "cit_rustup_dirs: $(find "${CIT_DIR}" -type d -name .rustup -prune 2>/dev/null | wc -l | tr -d ' ')"
        echo "cit_toolchain_dirs: $(find "${CIT_DIR}" -maxdepth 12 -type d -path '*/.rustup/toolchains/*' -prune 2>/dev/null | wc -l | tr -d ' ')"
    fi
    echo "rustup_procs: $(ps -Axo comm= | awk -F/ '$NF ~ /^(rustup|rustup-init|rustfmt)$/' | wc -l | tr -d ' ')"
    ps -Axo pid=,etime=,rss=,command= | grep -E '[/ ](rustup|rustup-init|rustfmt)( |$)' | head -n 10 | cut -c1-200
}

while true; do
    sample 2>&1 | sed 's/^/[MEM] /'
    sleep "${INTERVAL}"
done
