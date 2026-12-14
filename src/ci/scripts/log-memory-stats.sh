#!/bin/bash
# ignore-tidy-file-linelength

set -u
IFS=$'\n\t'

INTERVAL="${1:-30}"

sample() {
    echo "time: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "loadavg: $(sysctl -n vm.loadavg)"
    echo "swap: $(sysctl -n vm.swapusage)"
    echo "pressure_level: $(sysctl -n kern.memorystatus_vm_pressure_level)"
    memory_pressure -Q 2>&1 | grep -i 'free percentage'
    vm_stat | grep -E 'free|active|inactive|wired|compressor|Pageins|Pageouts|Swapins|Swapouts|Compressions|Decompressions'
    df -h / | tail -n 1
    ps -Axo rss=,pid=,comm= -m | head -n 5
}

while true; do
    sample 2>&1 | sed 's/^/[MEM] /'
    sleep "${INTERVAL}"
done
