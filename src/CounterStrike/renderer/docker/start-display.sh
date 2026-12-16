#!/bin/bash
# Run a separate, headless NVIDIA X server in the foreground.
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    echo "Usage: $0 [:display] [width] [height]"
    echo "Defaults: :2 1280 720. Run as the desktop user; Xorg uses sudo."
    exit 0
fi
display=${1:-:2}
width=${2:-1280}
height=${3:-720}
if [[ $# -gt 3 || ! $display =~ ^:(0|[1-9][0-9]*)$ || ! $width =~ ^[1-9][0-9]{2,3}$ ||
      ! $height =~ ^[1-9][0-9]{2,3}$ ]]; then
    echo "Usage: $0 [:display] [width] [height]" >&2
    exit 1
fi
if (( EUID == 0 )); then
    echo "Run as the desktop user, without sudo; the script uses sudo for Xorg." >&2
    exit 1
fi
for tool in Xorg xauth nvidia-smi python3 sudo; do
    command -v "$tool" >/dev/null || { echo "Missing command: $tool" >&2; exit 1; }
done
number=${display#:}
if [[ -e /tmp/.X11-unix/X$number || -e /tmp/.X$number-lock ]]; then
    echo "Display $display is already in use (or has a stale lock). Choose another." >&2
    exit 1
fi

umask 077
mkdir -p "${HOME}/.cache"
session_dir=${CS2_SESSION_DIR:-$(mktemp -d "${HOME}/.cache/cs2-display-${number}.XXXXXX")}
authority=$session_dir/Xauthority
touch "$authority"
cookie=$(python3 -c 'import secrets; print(secrets.token_hex(16))')
xauth -f "$authority" add "$display" MIT-MAGIC-COOKIE-1 "$cookie"
unset cookie
ln -sfn "$authority" "${HOME}/.cache/cs2-display-${number}.Xauthority"
# Select the first NVIDIA GPU and translate its PCI address for Xorg.
bus_id=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | python3 -c '
import sys
domain, bus, slot = sys.stdin.readline().strip().split(":")
device, function = slot.split(".")
print(f"PCI:{int(bus, 16)}@{int(domain, 16)}:{int(device, 16)}:{int(function, 16)}")
')
cat > "$session_dir/xorg.conf" <<EOF
Section "ServerFlags"
    Option "AutoAddDevices" "False"
    Option "AutoAddGPU" "False"
EndSection
Section "Device"
    Identifier "CS2GPU"
    Driver "nvidia"
    BusID "$bus_id"
    Option "ProbeAllGpus" "False"
EndSection
Section "Screen"
    Identifier "CS2Screen"
    Device "CS2GPU"
    DefaultDepth 24
    Option "AllowEmptyInitialConfiguration" "True"
    Option "UseDisplayDevice" "none"
    SubSection "Display"
        Depth 24
        Modes "${width}x${height}"
        Virtual $width $height
    EndSubSection
EndSection
EOF

echo "Starting $display at ${width}x${height}; leave this terminal running."
echo "For Docker and the viewer, use this authority file:"
echo "$authority"
echo "Xorg log: $session_dir/Xorg.log"
echo "Ctrl-C stops this display. Session files remain for debugging."
set -- sudo
if [[ ${CS2_NONINTERACTIVE:-0} == 1 ]]; then
    set -- "$@" -n
fi
set -- "$@" Xorg "$display" -config "$session_dir/xorg.conf" \
    -auth "$authority" -logfile "$session_dir/Xorg.log" \
    -nolisten tcp -noreset -sharevts -novtswitch

"$@" && exit 0
status=$?
if ! grep -Fqi 'UseDisplayDevice "None" is not supported with virtual display' "$session_dir/Xorg.log" 2>/dev/null; then
    exit "$status"
fi

echo "Retrying Xorg with the NVIDIA virtual display."
sed -i '/Option "UseDisplayDevice" "none"/d' "$session_dir/xorg.conf"
exec "$@"
