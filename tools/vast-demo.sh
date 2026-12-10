#!/usr/bin/env bash
# Put every GPU of a rented machine on the public demo with the clusterchat
# CLI, one supervised `clusterchat connect demo --lend` per GPU. For launch
# mode, when the demo runs the 27B model and visitors alone cannot cover it:
#
#   ./start.sh demo 27b
#   ./tools/vast-demo.sh ssh -i ~/.ssh/id_ed25519_vastai -p 41675 root@1.2.3.4 [--lend GB]
#   ...
#   ./start.sh demo 4b          then destroy the instance
#
# Give it the ssh command the provider handed you. -i, -o, -F, -J and the port
# are kept; port forwards, -N, -T and a trailing remote command are ignored.
# --lend is the GB each GPU lends (default: max, as much as fits).
#
# On the machine it:
#   1. reads the NVIDIA driver version and every GPU's PCI bus id,
#   2. installs Mesa's device-select layer, Node 22, supervisor and
#      clusterchat@latest if missing,
#   3. if no hardware Vulkan device shows up, installs the driver's Vulkan
#      library (libnvidia-gl-<major>) with dpkg, ignoring its dependencies:
#      rented containers bind-mount the driver's compute libraries and
#      firmware read-only, so apt cannot install them. That leaves apt
#      reporting unmet dependencies, which is why it runs after every apt
#      install,
#   4. writes /etc/supervisor/conf.d/clusterchat.conf with one program per
#      GPU, pinned to its card by PCI id and with its own cache and config
#      directories, and starts them.
#
# Run it again to pick up a new clusterchat release or a different --lend:
# it rewrites the config and restarts the programs. The browser-based peer
# (headless Chrome) is setup-gpu-peer.sh.

set -euo pipefail

usage() {
    sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

expand_tilde() {
    case $1 in
        "~")   printf '%s\n' "$HOME" ;;
        "~/"*) printf '%s\n' "$HOME/${1#"~/"}" ;;
        *)     printf '%s\n' "$1" ;;
    esac
}

# The machine to reach, from the ssh command (as in setup-gpu-peer.sh).
parse_ssh() {
    SSH_DEST= SSH_PORT= SSH_KEY= SSH_OPTS=()
    local args=("$@") user= dropped=() i=0 a v
    if [ ${#args[@]} -eq 1 ]; then read -ra args <<< "${args[0]}"; fi
    [ "${args[0]:-}" = ssh ] && args=("${args[@]:1}")

    while [ $i -lt ${#args[@]} ]; do
        a=${args[i]}
        case $a in
            -p)  SSH_PORT=${args[i+1]:-}; i=$((i + 2)) ;;
            -p*) SSH_PORT=${a#-p}; i=$((i + 1)) ;;
            -l)  user=${args[i+1]:-}; i=$((i + 2)) ;;
            -l*) user=${a#-l}; i=$((i + 1)) ;;
            -i|-F)
                v=$(expand_tilde "${args[i+1]:-}")
                [ "$a" = -i ] && SSH_KEY=$v
                SSH_OPTS+=("$a" "$v"); i=$((i + 2)) ;;
            -i*|-F*)
                v=$(expand_tilde "${a:2}")
                [ "${a:0:2}" = -i ] && SSH_KEY=$v
                SSH_OPTS+=("${a:0:2}" "$v"); i=$((i + 1)) ;;
            -o|-J|-c)
                SSH_OPTS+=("$a" "${args[i+1]:-}"); i=$((i + 2)) ;;
            -o*|-J*|-c*)
                SSH_OPTS+=("${a:0:2}" "${a:2}"); i=$((i + 1)) ;;
            -4|-6|-C)
                SSH_OPTS+=("$a"); i=$((i + 1)) ;;
            -L|-R|-D|-W|-S|-O|-Q|-e|-m|-E|-w|-b|-B|-I)
                dropped+=("$a ${args[i+1]:-}"); i=$((i + 2)) ;;
            -*)  dropped+=("$a"); i=$((i + 1)) ;;
            *)
                if [ -z "$SSH_DEST" ]; then SSH_DEST=$a
                else dropped+=("$a")
                fi
                i=$((i + 1)) ;;
        esac
    done

    if [ -z "$SSH_DEST" ]; then
        echo "no machine in that ssh command: expected something like root@1.2.3.4" >&2
        return 1
    fi
    if [ "$SSH_DEST" != "${SSH_DEST#ssh://}" ]; then
        SSH_DEST=${SSH_DEST#ssh://}
        case $SSH_DEST in
            *:[0-9]*) SSH_PORT=${SSH_PORT:-${SSH_DEST##*:}}; SSH_DEST=${SSH_DEST%:*} ;;
        esac
    fi
    [ -n "$user" ] && SSH_DEST=${user}@${SSH_DEST#*@}
    echo "reaching ${SSH_DEST}${SSH_PORT:+ on port $SSH_PORT}${SSH_KEY:+ with key $SSH_KEY}${dropped[*]:+, ignoring: ${dropped[*]}}" >&2
}

# What runs on the rented machine, as root (or with sudo). $1 is --lend's value.
REMOTE=$(cat <<'REMOTE_EOF'
set -euo pipefail
LEND=$1
SUDO=; [ "$(id -u)" = 0 ] || SUDO=sudo
export DEBIAN_FRONTEND=noninteractive

if ! command -v nvidia-smi > /dev/null; then
    echo "no nvidia-smi here: this needs an NVIDIA GPU machine" >&2; exit 1
fi
mapfile -t GPUS < <(nvidia-smi --query-gpu=driver_version,pci.bus_id,name --format=csv,noheader)
[ ${#GPUS[@]} -gt 0 ] || { echo "nvidia-smi lists no GPUs" >&2; exit 1; }
DRIVER=$(cut -d, -f1 <<< "${GPUS[0]}" | tr -d ' ')
MAJOR=${DRIVER%%.*}
echo "driver $DRIVER, ${#GPUS[@]} GPU(s):"
printf '  %s\n' "${GPUS[@]}"

# Everything apt installs goes in first, while dpkg is clean. The driver's
# GL package comes last and outside apt (below): installing it through apt
# leaves dpkg broken for every later install.
apt_updated=
apt_install() {
    [ -n "$apt_updated" ] || { $SUDO apt-get update -q; apt_updated=1; }
    $SUDO apt-get install -yq "$@"
}

hw_vulkan() {
    command -v vulkaninfo > /dev/null \
        && vulkaninfo --summary 2>/dev/null | grep -i deviceName | grep -qiv 'llvmpipe\|swiftshader'
}

# vulkan-tools for the check; mesa-vulkan-drivers for the device-select layer
# DRI_PRIME pins each program with.
want=()
command -v vulkaninfo > /dev/null || want+=(vulkan-tools libvulkan1)
[ -e /usr/share/vulkan/implicit_layer.d/VkLayer_MESA_device_select.json ] || want+=(mesa-vulkan-drivers)
command -v curl > /dev/null || want+=(curl ca-certificates)
command -v supervisord > /dev/null || want+=(supervisor)
[ ${#want[@]} -eq 0 ] || apt_install "${want[@]}"

node_major=$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)
if [ "$node_major" -lt 22 ]; then
    echo "installing Node 22"
    curl -fsSL https://deb.nodesource.com/setup_22.x | $SUDO bash - > /dev/null
    apt_install nodejs
fi

if hw_vulkan; then
    echo "hardware Vulkan: present"
else
    # libnvidia-gl-<major> depends on libnvidia-compute and nvidia-firmware,
    # whose files (libcuda.so.*, gsp_*.bin) the container runtime bind-mounts
    # read-only from the host: dpkg cannot replace them ("Invalid cross-device
    # link"), even with --force-overwrite, and apt is left broken. So the GL
    # package and its common files are fetched and installed alone, with
    # their dependencies ignored: the host already provides those.
    echo "no hardware Vulkan device: installing libnvidia-gl-$MAJOR without its dependencies"
    apt_install libwayland-server0 libnvidia-egl-wayland1 || true
    debs=$(mktemp -d)
    if (cd "$debs" && apt-get download -q "libnvidia-gl-$MAJOR" "libnvidia-common-$MAJOR"); then
        $SUDO dpkg --force-depends --force-overwrite -i "$debs"/*.deb \
            || echo "WARNING: dpkg reported errors installing libnvidia-gl-$MAJOR" >&2
        $SUDO ldconfig
    else
        echo "WARNING: could not download libnvidia-gl-$MAJOR; trying the ICD file alone" >&2
    fi
    rm -rf "$debs"
    icds=(/usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json)
    if [ ! -e "${icds[0]}" ] && [ ! -e "${icds[1]}" ] && ldconfig -p | grep -q libGLX_nvidia.so.0; then
        $SUDO mkdir -p /etc/vulkan/icd.d
        echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3"}}' \
            | $SUDO tee /etc/vulkan/icd.d/nvidia_icd.json > /dev/null
        echo "wrote /etc/vulkan/icd.d/nvidia_icd.json"
    fi
    if hw_vulkan; then
        echo "hardware Vulkan: present"
    else
        echo "WARNING: still no hardware Vulkan device. On a container, the host must expose" >&2
        echo "  the NVIDIA 'graphics' capability (NVIDIA_DRIVER_CAPABILITIES=all)." >&2
    fi
fi
echo "installing clusterchat@latest"
$SUDO npm install -g --no-audit --no-fund clusterchat@latest > /dev/null
BIN=$(command -v clusterchat)
echo "clusterchat $("$BIN" --version 2>/dev/null || echo '(version unknown)') at $BIN"

# One program per GPU. DRI_PRIME wants the PCI id as pci-DDDD_BB_DD_F in
# lower case; nvidia-smi gives 00000000:02:00.0.
CONF=/etc/supervisor/conf.d/clusterchat.conf
tmp=$(mktemp)
NAMES=()
i=0
for g in "${GPUS[@]}"; do
    bus=$(cut -d, -f2 <<< "$g" | tr -d ' ' | tr 'A-F' 'a-f')
    dom=${bus%%:*}; dom=${dom: -4}; rest=${bus#*:}
    pci="pci-${dom}_${rest//[:.]/_}"
    name=clusterchat-gpu$i
    home=/root/cc-gpu$i
    $SUDO mkdir -p "$home/cache" "$home/config"
    cat >> "$tmp" <<EOF
[program:$name]
command=$BIN connect demo --lend $LEND --no-bridge --direct
environment=DRI_PRIME="$pci",MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE="1",XDG_CACHE_HOME="$home/cache",XDG_CONFIG_HOME="$home/config",HOME="$home"
directory=$home
autostart=true
autorestart=true
startsecs=10
stopasgroup=true
killasgroup=true
stdout_logfile=/var/log/$name.log
stdout_logfile_maxbytes=10MB
redirect_stderr=true

EOF
    NAMES+=("$name")
    echo "  $name -> $pci"
    i=$((i + 1))
done
$SUDO install -m 644 "$tmp" "$CONF"
rm -f "$tmp"

if ! $SUDO supervisorctl status > /dev/null 2>&1 && ! $SUDO supervisorctl pid > /dev/null 2>&1; then
    echo "starting supervisord"
    $SUDO supervisord -c /etc/supervisor/supervisord.conf
    sleep 2
fi
$SUDO supervisorctl reread
$SUDO supervisorctl update
# update leaves unchanged programs running: restart them so a new release
# or a new --lend takes effect.
$SUDO supervisorctl restart "${NAMES[@]}" > /dev/null
sleep 15
$SUDO supervisorctl status
for n in "${NAMES[@]}"; do
    echo "--- $n (tail /var/log/$n.log)"
    $SUDO tail -n 8 "/var/log/$n.log" 2>/dev/null || true
done
REMOTE_EOF
)

LEND=max
ARGS=()
while [ $# -gt 0 ]; do
    case $1 in
        --lend) LEND=${2:?--lend needs a value: GB or max}; shift 2 ;;
        --lend=*) LEND=${1#--lend=}; shift ;;
        -h|--help) usage ;;
        *) ARGS+=("$1"); shift ;;
    esac
done
[ ${#ARGS[@]} -gt 0 ] || usage 1
if ! [[ $LEND =~ ^([0-9]+(\.[0-9]+)?|max)$ ]]; then
    echo "--lend $LEND: give a number of GB or max" >&2; exit 1
fi

parse_ssh "${ARGS[@]}"
ssh ${SSH_OPTS[@]:+"${SSH_OPTS[@]}"} ${SSH_PORT:+-p "$SSH_PORT"} "$SSH_DEST" bash -s -- "$LEND" <<< "$REMOTE"
