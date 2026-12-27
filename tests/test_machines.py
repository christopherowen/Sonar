"""What a machine says about itself becomes a few plain fields, and nothing that names the machine."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sonar import __main__ as cli, machines, suite

SPARK = """vendor=NVIDIA
model=NVIDIA_DGX_Spark
revision=A.7
firmware=5.36_0ACUM028
kernel=7.0.0-1027-nvidia
page_size=4096
driver=580.196.07
gpu=NVIDIA GB10
os=Ubuntu 24.04.5 LTS
dgx_os=7.6.0
network_firmware=28.45.4028
"""


class MachinesTest(unittest.TestCase):
    def test_a_spark(self):
        found = machines.parse(SPARK)
        self.assertEqual((found["model"], found["kernel"], found["driver"], found["page_size"]), ("NVIDIA DGX Spark", "7.0.0-1027-nvidia", "580.196.07", 4096))
        self.assertEqual(found["firmware"], "5.36_0ACUM028")  # only names lose their underscores
        self.assertEqual(set(found), set(machines.KEYS) - {"vendor"})

    def test_a_sister_model_carries_its_makers_name(self):
        for vendor, model, name in (("ASUSTeK COMPUTER INC.", "GX10", "ASUSTeK COMPUTER INC. GX10"), ("HP", "HP ZGX Nano G1n AI Station", "HP ZGX Nano G1n AI Station")):
            self.assertEqual(machines.parse(f"vendor={vendor}\nmodel={model}\n")["model"], name)

    def test_what_a_machine_does_not_say_is_left_out(self):
        self.assertEqual(machines.parse("vendor=\nmodel=Default string\nkernel=6.1\ndriver=\nnoise\nserial=123\n"), {"kernel": "6.1"})

    def test_the_script_runs_here_and_names_no_machine(self):
        found = machines.describe(["local"])[0]
        self.assertTrue(found["kernel"])
        for secret in ("serial", "hostname", "uuid", "uname -n", "SERIAL"):
            self.assertNotIn(secret, machines.SCRIPT)

    def test_a_suite_records_every_named_machine_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            definition = Path(tmp) / "suite.json"
            definition.write_text(json.dumps({"name": "none", "description": "x", "steps": []}))
            with mock.patch.object(machines, "describe", return_value=[{"kernel": "7"}, {"kernel": "7"}]) as asked, mock.patch.object(suite, "check", return_value=[]), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                cli.main(["suite", "http://unused", "--suite", str(definition), "--out", f"{tmp}/out", "--node", "a", "--node", "b", "--node", "a"])
            asked.assert_called_once_with(["a", "b"])
            index = (Path(tmp) / "out" / "suite.json").read_text()
            self.assertEqual(json.loads(index)["machines"], [{"kernel": "7"}] * 2)


if __name__ == "__main__":
    unittest.main()
