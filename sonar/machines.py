"""What the machines were while a suite ran: the Spark's model, its kernel and its NVIDIA driver.

An engine can gain or lose speed from a driver or kernel update alone, so a figure without them is
hard to compare later. Host names, addresses and serial numbers are never read.
"""

import concurrent.futures
import subprocess

# What must be known of every machine; the rest is kept when the machine says it.
NEEDED = ("model", "kernel", "driver")
SCRIPT = r"""
say() { printf '%s=%s\n' "$1" "$2"; }
d=/sys/class/dmi/id
say vendor "$(cat $d/sys_vendor 2>/dev/null)"
say model "$(cat $d/product_name 2>/dev/null)"
say revision "$(cat $d/product_version 2>/dev/null)"
say firmware "$(cat $d/bios_version 2>/dev/null)"
say kernel "$(uname -r)"
say page_size "$(getconf PAGESIZE)"
say driver "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1)"
say gpu "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)"
say os "$(. /etc/os-release 2>/dev/null; printf %s "$PRETTY_NAME")"
say dgx_os "$(. /etc/dgx-release 2>/dev/null; printf %s "${DGX_OTA_VERSION:-$DGX_SWBUILD_VERSION}")"
say network_firmware "$(cat /sys/class/infiniband/*/fw_ver 2>/dev/null | sort -u | paste -sd, -)"
"""
KEYS = tuple(line.split()[1] for line in SCRIPT.splitlines() if line.startswith("say "))
# What a board's firmware says when its maker filled in nothing.
BLANK = {"", "n/a", "[n/a]", "none", "default string", "to be filled by o.e.m.", "not specified", "system product name", "system manufacturer"}


def parse(text: str) -> dict:
    """One machine's details from the script's lines."""
    found = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        value = " ".join(value.replace("_", " ").split() if key in ("vendor", "model") else value.split())
        if sep and key in KEYS and value.lower() not in BLANK:
            found[key] = value
    vendor, model = found.pop("vendor", ""), found.get("model")
    if model and vendor and not model.lower().startswith(vendor.split()[0].lower()):
        found["model"] = f"{vendor} {model}"
    if "page_size" in found:
        found["page_size"] = int(found["page_size"])
    return found


def describe(nodes: list[str]) -> list[dict]:
    """Every machine's details, in order. ``local`` is this machine; anything else is an ssh name."""
    def one(node: str) -> dict:
        command = ["sh", "-c", SCRIPT] if node == "local" else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", node, SCRIPT]
        done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        if done.returncode == 255 and node != "local":  # ssh's own failure
            raise RuntimeError(f"machine {nodes.index(node) + 1} of {len(nodes)} can't be reached over ssh")
        return parse(done.stdout)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(nodes))) as pool:
        return list(pool.map(one, nodes))
