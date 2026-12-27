#!/usr/bin/env python3
"""Read a DGX Spark's own whole-system power sensor, with nothing to install.

The Spark's firmware keeps live power readings on one page of memory. DGX OS ships no driver that
shows them, so its usual tools only report the GPU. It does ship Linux's own ``uio`` module, which
lets ordinary programs read such a page. Turn that on once on every Spark after each restart:

    sudo python3 power_sensor.py on

``off`` undoes it, as does a restart. The page also holds the firmware's power limits. This program
opens it for reading only, and so must every other user but root.
"""
import glob
import mmap
import os
from pathlib import Path
import subprocess
import sys
import time

DEVICES = "/sys/bus/platform/devices"
DRIVER = "/sys/bus/platform/drivers/uio_pdrv_genirq"
TABLES = "/sys/firmware/acpi/tables"
NODES = "/dev"
PAGE = 0x1C238000  # where the firmware keeps its power readings
SYS_TOTAL = 0x300  # milliwatts drawn by the whole Spark
# The firmware's own list of what is where: this name, then a two-byte offset.
LISTED = b"SPBM_TE_SYS_TOTAL_TELEMETRY_OFFSET\x00\x0b" + SYS_TOTAL.to_bytes(2, "little")


def device():
    found = glob.glob(DEVICES + "/NVDA8800:*")
    if len(found) != 1:
        raise RuntimeError("this machine does not show the Spark's power sensor")
    return Path(found[0])


def sensor():
    """Map the page read-only and return a function that reads the whole Spark's watts."""
    for area in sorted(device().glob("uio/uio*/maps/map*")):
        start, offset, size = (int((area / name).read_text(), 16) for name in ("addr", "offset", "size"))
        if start + offset == PAGE:
            node = os.open(f"{NODES}/{area.parent.parent.name}", os.O_RDONLY)
            page = mmap.mmap(node, size, mmap.MAP_SHARED, mmap.PROT_READ, offset=int(area.name[3:]) * mmap.PAGESIZE)
            words = memoryview(page).cast("I")  # whole words: the page is a device, not ordinary memory
            return lambda: words[(offset + SYS_TOTAL) // 4] / 1000
    raise RuntimeError("the power sensor is off")


def turn_on():
    spark = device()
    if (spark / "driver").exists():
        name = (spark / "driver").resolve().name
        if name != Path(DRIVER).name:
            return f"the {name} driver already reads this sensor"
    else:
        if not any(LISTED in Path(table).read_bytes() for table in glob.glob(TABLES + "/[DS]SDT*")):
            raise RuntimeError("this firmware does not list the power reading where we expect it, so nothing was changed")
        subprocess.run(["modprobe", "uio_pdrv_genirq"], check=True)
        (spark / "driver_override").write_text(Path(DRIVER).name)
        try:
            (Path(DRIVER) / "bind").write_text(spark.name)
        except OSError:
            (spark / "driver_override").write_text("\n")
            raise
    for entry in spark.glob("uio/uio*"):
        os.chmod(f"{NODES}/{entry.name}", 0o444)
    return f"on: this Spark draws {sensor()():.1f} W"


def turn_off():
    spark = device()
    if (spark / "driver").exists() and (spark / "driver").resolve().name == Path(DRIVER).name:
        (Path(DRIVER) / "unbind").write_text(spark.name)
        (spark / "driver_override").write_text("\n")
        subprocess.run(["modprobe", "-r", "-q", "uio_pdrv_genirq"])  # stays loaded if anything else uses it
    return "off"


def main(action):
    if action in ("on", "off"):
        print(turn_on() if action == "on" else turn_off())
        return
    watts = sensor()
    while True:
        value = watts()
        if 0 < value <= 1000:
            print(f"system {round(value * 1e6)}", flush=True)
        if action == "check":
            return
        time.sleep(1)


if __name__ == "__main__":
    if sys.argv[1:] not in (["on"], ["off"], ["check"], ["read"]):
        sys.exit("usage: sudo python3 power_sensor.py on|off")
    try:
        main(sys.argv[1])
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"power sensor: {exc}")
