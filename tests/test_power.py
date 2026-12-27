"""Power and heat: what a step is charged with, when there is no figure, and the Spark's own
sensor read from a copy of the files it shows (no GPU, no root)."""

import contextlib
import io
import json
import mmap
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from sonar import __main__ as cli, power_sensor
from sonar.power import SCRIPT, PowerWatch, output_tokens, reading

from .plain_server import PlainServer


class PowerTest(unittest.TestCase):
    REAL_POPEN = subprocess.Popen

    def watch(self, *machines):
        watch = PowerWatch.__new__(PowerWatch)
        watch.epoch, watch.lock, watch.steps = 100.0, threading.Lock(), {}
        watch.scopes, watch.samples = ["gpu"] * len(machines), [list(machine) for machine in machines]
        watch.heat, watch.meters = [[] for _ in machines], []
        return watch

    def test_a_step_sums_the_machines_and_counts_only_its_own_window(self):
        before = [(t, 900.0) for t in range(10)]
        watch = self.watch(before + [(t, 80.0) for t in range(10, 31)], before + [(t, 120.0) for t in range(10, 31)])
        entry = watch.record("c1", 110.0, 130.0, 4000)
        self.assertEqual((entry["watts"], entry["joules"], entry["output_tokens"], entry["joules_per_1k_output_tokens"]),
                         (200.0, 4000.0, 4000, 1000.0))
        self.assertEqual(watch.receipt()["steps"], {"c1": [10.0, 30.0]})

    def test_heat_reports_the_hottest_and_the_longest_slowed_machine(self):
        power = [(t, 80.0) for t in range(30)]
        watch = self.watch(power, power)
        watch.heat = [[(1, 95, 7.0), (12, 61, 7.0), (20, 64, 7.5), (28, 63, 9.0)], [(12, 71, 0.0), (28, 70, 0.25)]]
        entry = watch.record("c1", 110.0, 129.0)
        self.assertEqual((entry["max_gpu_c"], entry["thermal_slowdown_s"]), (71, 2.0))
        watch.heat[1] = []
        self.assertNotIn("max_gpu_c", watch.record("c1", 110.0, 129.0))
        self.assertEqual([reading(line) for line in ("61, 1500000, 500000", "61, [N/A], 0")], [("heat", 61.0, 2.0), None])

    def test_wall_meters_replace_the_machines_own_readings(self):
        gpu = [(t, 50.0) for t in range(30)]
        watch = self.watch(gpu, gpu)
        watch.meters = [[(t, 130.0) for t in range(30)], [(t, 110.0) for t in range(30)]]
        entry = watch.record("c1", 100.0, 125.0, 2000)
        self.assertEqual((entry["watts"], entry["joules"], entry["joules_per_1k_output_tokens"]), (240.0, 6000.0, 3000.0))
        receipt = watch.receipt()
        self.assertEqual((receipt["scope"], receipt["nodes"], len(receipt["meters"])), ("wall", 2, 2))
        # A meter in the wrong unit or missing a machine reads less than the GPUs alone.
        watch.meters = [[(t, 0.24) for t in range(30)]]
        self.assertIn("read less than the machines' own sensors", watch.record("c1", 100.0, 125.0)["skip"])
        watch.meters = [watch.meters[0][:8]]
        self.assertIn("a meter's power readings stopped", watch.record("c1", 100.0, 125.0)["skip"])
        self.assertNotIn("meters", self.watch(gpu).receipt())

    def popen(self, command, **options):
        """The machines' own readers answer once, one with a driver and one without. Meter commands really run."""
        if options.get("shell"):
            return self.REAL_POPEN(command, **options)
        return mock.Mock(stdout=["system 60000000\n" if "a" in command else "40.0\n"])

    def test_a_meter_command_prints_watts_or_stops_the_run(self):
        def ready(*meters, timeout=5):
            with mock.patch("sonar.power.subprocess.Popen", side_effect=self.popen):
                watch = PowerWatch(["a", "b"], meters)
                try:
                    watch.wait_ready(timeout=timeout)
                finally:
                    watch.close()
            return watch

        watch = ready("echo 131.5", "printf '%s\\n' 98")
        self.assertEqual((watch.scope, [meter[0][1] for meter in watch.meters]), ("wall", [131.5, 98.0]))
        for bad in ("echo off", "echo 90; exit 3", "echo '61, 0, 0'"):
            with self.assertRaisesRegex(RuntimeError, "no reading from power meter 2 of 2"):
                ready("echo 131.5", bad, timeout=0.3)

    def test_missing_readings_give_no_figure(self):
        full = [(t, 80.0) for t in range(30)]
        for partial, why in (([(1, 80.0)], "fewer than 5"), (full[:12], "stopped for over 10 seconds"),
                             (full[:8] + full[20:], "stopped for over 10 seconds")):
            self.assertIn(why, self.watch(full, partial).record("c1", 100.0, 129.0)["skip"])
        entry = self.watch(full).record("prefill", 100.0, 129.0, None)
        self.assertEqual(entry["watts"], 80.0)
        self.assertNotIn("joules_per_1k_output_tokens", entry)
        self.assertEqual([reading(line) for line in ("system 151250000", "84.97", "[N/A]", "system ", "nan", "-1")],
                         [("system", 151.25), ("gpu", 84.97), None, None, None, None])

    def test_an_uncounted_request_leaves_the_step_without_a_token_figure(self):
        def table(*counts):
            return {"request_table": {"columns": ["index", "completion_tokens"], "rows": [[i, n] for i, n in enumerate(counts)]}}
        self.assertEqual(output_tokens("run", table(5, 7)), 12)
        self.assertIsNone(output_tokens("run", table(5, None)))
        self.assertIsNone(output_tokens("run", table()))
        self.assertEqual(output_tokens("rewrite", {"rounds": [{"completion_tokens": 3}, {"completion_tokens": 4}]}), 7)
        self.assertIsNone(output_tokens("prefill", {"samples": []}))

    def test_a_run_without_a_reading_stops_before_the_first_step(self):
        for machines in (("local", "local"), ("-oProxyCommand=x",)):
            with self.assertRaisesRegex(ValueError, "name each machine once"):
                PowerWatch(machines)
        with mock.patch("sonar.power.subprocess.Popen", side_effect=lambda *a, **k: mock.Mock(stdout=["[N/A]\n"])):
            with self.assertRaisesRegex(RuntimeError, "no power reading from machine 1 of 1"):
                PowerWatch(["local"]).wait_ready(timeout=0.3)
        with self.assertRaisesRegex(SystemExit, "--power-meter needs --power-node"):
            cli.main(["suite", "http://127.0.0.1:9", "--out", "unused", "--power-meter", "echo 200"])

    def test_a_suite_records_energy_beside_its_steps(self):
        definition = {"name": "power", "steps": [{"id": "c2", "command": "run", "args": {
            "no_vllm": True, "concurrency": 2, "warmup": 0.1, "duration": 1.0, "batches": 2, "max_tokens": 8}}]}
        with PlainServer() as server, tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tool = tmp / "bin/nvidia-smi"
            tool.parent.mkdir()
            tool.write_text('#!/bin/sh\ncase "$1" in *temperature*) n=0; while :; do echo "6$((n % 5)), $((n * 100000)), 0"; '
                            'n=$((n + 1)); sleep 0.02; done;; esac\nwhile :; do echo 80.00; sleep 0.02; done\n')
            tool.chmod(0o755)
            (tmp / "suite.json").write_text(json.dumps(definition))
            with mock.patch.dict(os.environ, {"PATH": f"{tool.parent}:{os.environ['PATH']}"}), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as log:
                self.assertEqual(cli.main(["suite", server.url, "--suite", str(tmp / "suite.json"), "--out", str(tmp / "out"),
                                           "--power-node", "local"]), 0)
            index, receipt, run = (json.loads((tmp / "out" / name).read_text()) for name in ("suite.json", "power.json", "c2.json"))
        energy = index["steps"][0]["energy"]
        self.assertEqual((index["power"], energy["watts"]), ({"test": "power/1", "scope": "gpu", "machines": 1}, 80.0))
        self.assertEqual(energy["output_tokens"], output_tokens("run", run))
        self.assertGreaterEqual(energy["max_gpu_c"], 60)
        self.assertEqual(list(receipt["steps"]), ["c2"])
        self.assertIn("only GPU power can be read here", log.getvalue())


class SensorTest(unittest.TestCase):
    def test_the_driver_reading_is_found_by_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            device = Path(tmp) / "hwmon3"
            device.mkdir()
            for number, label in ((1, "gpu"), (2, "sys_total")):
                (device / f"power{number}_label").write_text(label + "\n")
                (device / f"power{number}_input").write_text(f"{number}000000\n")
            script = SCRIPT.replace("/sys/class/hwmon", tmp).replace("sleep 1", "exit").replace("nvidia-smi", "true")
            self.assertEqual(subprocess.run(["sh", "-c", script], capture_output=True, text=True).stdout, "system 2000000\n")

    def fake_spark(self, tmp, milliwatts=151250, page_size=4096, listed=0x300):
        """The files a Spark shows once its sensor is on: a page that starts part-way into the mapped area."""
        spark = tmp / "devices/NVDA8800:00"
        for number, address in ((0, 0x05170000), (1, power_sensor.PAGE)):
            area = spark / f"uio/uio7/maps/map{number}"
            area.mkdir(parents=True)
            start = address // page_size * page_size
            for name, value in (("addr", start), ("offset", address - start), ("size", 65536)):
                (area / name).write_text(f"{value:#x}\n")
        page = bytearray(b"\xff" * 65536)
        at = power_sensor.PAGE % page_size + 0x300
        page[at:at + 4] = milliwatts.to_bytes(4, "little")
        for name in ("dev", "driver", "tables"):
            (tmp / name).mkdir()
        (tmp / "dev/uio7").write_bytes(b"\xff" * mmap.PAGESIZE + page)
        (tmp / "tables/DSDT").write_bytes(b"..SPBM_TE_SYS_TOTAL_TELEMETRY_OFFSET\0\x0b" + listed.to_bytes(2, "little") + b"..")
        return {"DEVICES": str(tmp / "devices"), "DRIVER": str(tmp / "driver"), "TABLES": str(tmp / "tables"), "NODES": str(tmp / "dev")}

    def test_the_built_in_sensor_is_read_without_a_driver(self):
        for page_size in (4096, 65536):
            with tempfile.TemporaryDirectory() as tmp:
                paths = self.fake_spark(Path(tmp), page_size=page_size)
                script = SCRIPT.replace("sleep 1", "exit").replace("time.sleep(1)", "sys.exit()").replace("/sys/class/hwmon", tmp)
                for name, value in paths.items():
                    script = script.replace(f'"{getattr(power_sensor, name)}"', f'"{value}"')
                script = script.replace("nvidia-smi", "echo 40.0; true")
                run = lambda: subprocess.run(["sh", "-c", script], capture_output=True, text=True).stdout.splitlines()
                self.assertEqual([line for line in run() if line.startswith("system")], ["system 151250000"])
                # Off, the reading is nvidia-smi's.
                (Path(tmp) / "devices/NVDA8800:00/uio/uio7/maps/map1/addr").write_text("0x0\n")
                self.assertFalse([line for line in run() if line.startswith("system")])

    def test_turning_the_sensor_on_changes_nothing_it_cannot_vouch_for(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            spark = tmp / "devices/NVDA8800:00"
            with mock.patch.multiple(power_sensor, **self.fake_spark(tmp)), mock.patch("sonar.power_sensor.subprocess.run") as modprobe:
                self.assertEqual(power_sensor.turn_on(), "on: this Spark draws 151.2 W")
                modprobe.assert_called_once_with(["modprobe", "uio_pdrv_genirq"], check=True)
                self.assertEqual(((tmp / "driver/bind").read_text(), (spark / "driver_override").read_text()), ("NVDA8800:00", "driver"))
                self.assertEqual((tmp / "dev/uio7").stat().st_mode & 0o777, 0o444)
                (spark / "driver").symlink_to(tmp / "driver")
                self.assertEqual(power_sensor.turn_off(), "off")
                self.assertEqual(modprobe.call_args.args[0][:2], ["modprobe", "-r"])
                self.assertEqual(((tmp / "driver/unbind").read_text(), (spark / "driver_override").read_text()), ("NVDA8800:00", "\n"))
                (spark / "driver").unlink()
                (tmp / "spbm").mkdir()
                (spark / "driver").symlink_to(tmp / "spbm")
                self.assertEqual(power_sensor.turn_on(), "the spbm driver already reads this sensor")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with mock.patch.multiple(power_sensor, **self.fake_spark(tmp, listed=0x304)), mock.patch("sonar.power_sensor.subprocess.run") as modprobe:
                with self.assertRaisesRegex(RuntimeError, "nothing was changed"):
                    power_sensor.turn_on()
                modprobe.assert_not_called()
                self.assertFalse((tmp / "driver/bind").exists())


if __name__ == "__main__":
    unittest.main()
