"""Failure rows for an incomplete i-PI ladder.

The tests build the comparison from CSV rows.
i-PI stays unlaunched.
"""

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import h3lsth_ipi as harness


def _spectral(path, temperatures):
    header = (
        "repeat,temperature_K,log_kappa,bar,forces,hvps,"
        "setup_forces,setup_hvps,wall_s,reactant_Ha,saddle_Ha"
    )
    lines = [header]
    for temperature in temperatures:
        for repeat in range(harness.REPEATS):
            lines.append(
                f"{repeat},{temperature:.6f},1.0,1.0e-5,10,20,1,0,0.1,0.0,0.01"
            )
    Path(path).write_text("\n".join(lines) + "\n")


def _ok(full_beads, ln_k, zero_cm=1.0, kept_cm=50.0):
    return {
        "ok": True,
        "ln_k": str(ln_k),
        "full_beads": full_beads,
        "pes_calls": 10,
        "wall_s": 0.2,
        "zero_cm": zero_cm,
        "kept_cm": kept_cm,
    }


def _fail(full_beads, reason):
    return {
        "ok": False,
        "ln_k": "",
        "full_beads": full_beads,
        "pes_calls": "",
        "wall_s": "",
        "reason": reason,
    }


def _rows_by_temperature(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


class CompareFailures(unittest.TestCase):
    def test_timeout_at_the_top_rung_is_not_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spectral = root / "spectral.csv"
            out = root / "comparison.csv"
            _spectral(spectral, harness.TEMPERATURES)
            ipi = {
                harness.TEMPERATURES[0]: [
                    _ok(32, -21.69),
                    _ok(64, -21.91),
                    _fail(128, "the driver timed out"),
                ],
                harness.TEMPERATURES[1]: [],
            }
            table = harness.compare(spectral, ipi, {}, out)
            stored = _rows_by_temperature(out)
            self.assertEqual(len(stored), len(harness.TEMPERATURES))
            for row in stored:
                self.assertEqual(row["success"], "0")
                self.assertEqual(row["ipi_bar"], "")
            self.assertTrue(all(record["success"] is False for record in table))

    def test_a_single_rung_records_no_bar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spectral = root / "spectral.csv"
            out = root / "comparison.csv"
            _spectral(spectral, harness.TEMPERATURES)
            ipi = {
                harness.TEMPERATURES[0]: [_ok(16, -16.1)],
                harness.TEMPERATURES[1]: [],
            }
            harness.compare(spectral, ipi, {}, out)
            stored = _rows_by_temperature(out)
            self.assertEqual(stored[0]["success"], "0")
            self.assertEqual(stored[0]["ipi_bar"], "")
            self.assertEqual(stored[0]["ln_k_ipi"], "")

    def test_a_missing_binary_names_itself(self):
        with self.assertRaises(SystemExit) as caught:
            harness._on_path("rgpot-ipi-driver-not-installed")
        self.assertIn("rgpot-ipi-driver-not-installed", str(caught.exception))

    def test_a_missing_engine_names_the_variable(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RGPOT_POTLIBC_ENGINE", None)
            with self.assertRaises(SystemExit) as caught:
                harness._env()
        self.assertIn("RGPOT_POTLIBC_ENGINE", str(caught.exception))

    def test_library_path_is_inherited(self):
        with mock.patch.dict(
            os.environ,
            {
                "RGPOT_POTLIBC_ENGINE": "/engine.so",
                "POTLIBC_PLUGIN_DIR": "/plugins",
                "LD_LIBRARY_PATH": "/keep",
            },
        ):
            env = harness._env()
        self.assertEqual(env["LD_LIBRARY_PATH"], "/keep")
        self.assertNotIn("/tmp/rgpot-build", env["LD_LIBRARY_PATH"])

    def test_another_ipi_version_is_refused(self):
        with mock.patch.object(harness, "_installed_ipi_version", return_value="3.2.0"):
            with self.assertRaises(SystemExit) as caught:
                harness.require_ipi_version()
        self.assertIn("3.3.1", str(caught.exception))
        self.assertIn("3.2.0", str(caught.exception))

    def test_a_killed_server_leaves_no_socket_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            socket = Path(tmp) / "ipi_h3p1t00"
            socket.write_text("")
            server = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            harness._stop(server, socket)
            self.assertIsNotNone(server.returncode)
            self.assertFalse(socket.exists())

    def test_the_pinned_ipi_version_is_accepted(self):
        with mock.patch.object(harness, "_installed_ipi_version", return_value="3.3.1"):
            harness.require_ipi_version()

    def test_an_incomplete_opt_in_records_success_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spectral = root / "spectral.csv"
            out = root / "comparison.csv"
            temperatures = list(harness.TEMPERATURES) + [harness.OPTIONAL_TEMPERATURE]
            _spectral(spectral, temperatures)
            ipi = {
                harness.TEMPERATURES[0]: [_fail(16, "stopped")],
                harness.TEMPERATURES[1]: [],
                harness.OPTIONAL_TEMPERATURE: [_fail(16, "stopped")],
            }
            with mock.patch.dict(os.environ, {"H3IPI_EXTRA_TEMPS": "206.86"}):
                harness.compare(spectral, ipi, {}, out)
            stored = _rows_by_temperature(out)
            self.assertEqual(len(stored), 3)
            self.assertTrue(all(row["success"] == "0" for row in stored))
        finished = {
            temperature: [_ok(beads, -1.0) for beads in (16, 32, 64, 128)]
            for temperature in harness.TEMPERATURES
        }
        finished[harness.OPTIONAL_TEMPERATURE] = [_fail(16, "stopped")]
        self.assertEqual(harness.unfinished(finished), [])

    def test_opt_in_temperatures_run_after_the_required_ones(self):
        quiet = [_ok(beads, -1.0) for beads in (16, 32, 64, 128)]
        cold = harness.OPTIONAL_TEMPERATURE
        env = {"H3IPI_EXTRA_TEMPS": f"{harness.TEMPERATURES[0]}, 206.86,206.86"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(harness.extra_temperatures(), (cold,))
            for first, expected in (
                (quiet, [*harness.TEMPERATURES, cold]),
                ([_fail(16, "stopped")], [harness.TEMPERATURES[0]]),
            ):
                ran = []

                def fake(work, temperature, info, address_base, first=first):
                    ran.append(temperature)
                    return first if temperature == harness.TEMPERATURES[0] else quiet

                with mock.patch.object(harness, "run_temperature", fake):
                    rows = harness.run_ladders("/tmp/unused", {}, "p")
                self.assertEqual(ran, expected)
                self.assertEqual(list(rows), expected)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("H3IPI_EXTRA_TEMPS", None)
            self.assertEqual(harness.extra_temperatures(), ())

    def test_the_spectral_bar_is_the_larger_spread(self):
        with tempfile.TemporaryDirectory() as tmp:
            spectral = Path(tmp) / "spectral.csv"
            _spectral(spectral, harness.TEMPERATURES)
            quiet = harness.spectral_summary(spectral)[harness.TEMPERATURES[0]]
            self.assertEqual(quiet["bar"], 1.0e-5)
            first = f"0,{harness.TEMPERATURES[0]:.6f},"
            text = spectral.read_text().replace(first + "1.0,", first + "1.1,")
            spectral.write_text(text)
            loud = harness.spectral_summary(spectral)[harness.TEMPERATURES[0]]
            self.assertAlmostEqual(loud["bar"], loud["std_log_kappa"])
            self.assertGreater(loud["bar"], loud["mean_bar"])

    def test_hydrogen_masses_match(self):
        harness.assert_masses_match()

    def test_a_different_ipi_mass_is_refused(self):
        import ipi.utils.units as units

        with mock.patch.dict(units.Elements.mass_list, {"H": 1.00782503207}):
            with self.assertRaises(SystemExit) as caught:
                harness.assert_masses_match()
        self.assertIn("1.00794", str(caught.exception))
        self.assertIn("1.00782503207", str(caught.exception))

    def test_a_different_ipi_amu_is_named(self):
        import ipi.utils.units as units

        with mock.patch.object(units.Constants, "amu", 1822.888486209):
            with self.assertRaises(SystemExit) as caught:
                harness.assert_masses_match()
        self.assertIn("1822.888486209", str(caught.exception))

    def test_a_quiet_dropped_mode_is_accepted(self):
        self.assertEqual(harness.require_rigid_zeros(20.3), 20.3)

    def test_a_loud_dropped_mode_is_refused(self):
        with self.assertRaises(harness.DroppedModeError) as caught:
            harness.require_rigid_zeros(harness.ZERO_CM)
        message = str(caught.exception)
        self.assertIn("zero_cm", message)
        self.assertIn("ZERO_CM", message)

    def test_the_dropped_mode_keeps_its_sign(self):
        rest_cm = harness.np.array([-38.586, 5.0, -3.0, 2.0, 1.0, 0.5, 776.98, -800.0])
        dropped = harness.np.argsort(harness.np.abs(rest_cm))[:6]
        zero_cm, kept_cm = harness.dropped_and_kept_cm(rest_cm, dropped)
        self.assertEqual(zero_cm, -38.586)
        self.assertEqual(kept_cm, 776.98)
        self.assertFalse(harness.guard_passes(_ok(64, -1.0, zero_cm=zero_cm)))
        _zero, nothing = harness.dropped_and_kept_cm(rest_cm[:6], dropped[dropped < 6])
        self.assertEqual(nothing, "")

    def test_a_nan_dropped_mode_is_refused(self):
        with self.assertRaises(harness.DroppedModeError):
            harness.require_rigid_zeros(float("nan"))
        self.assertFalse(harness.guard_passes(_ok(128, -1.0, zero_cm="nan")))

    def test_an_imaginary_lower_endpoint_extends_the_ladder(self):
        rows = [
            _ok(16, -16.1),
            _ok(32, -16.2),
            _ok(64, -16.21, zero_cm=-40.0),
            _ok(128, -16.22, zero_cm=9.7, kept_cm=80.0),
        ]
        self.assertEqual(harness.next_full_beads(rows), 256)
        self.assertIsNone(harness.select_bar(rows))
        rows.append(_ok(256, -16.23, zero_cm=-8.0, kept_cm=40.0))
        chosen = harness.select_bar(rows)
        self.assertEqual((chosen["lo"], chosen["hi"]), (128, 256))
        self.assertAlmostEqual(chosen["width"], abs(-16.23 - -16.22))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spectral = root / "spectral.csv"
            out = root / "comparison.csv"
            _spectral(spectral, harness.TEMPERATURES)
            quiet = [_ok(beads, -1.0) for beads in (16, 32, 64, 128)]
            extended = [
                _ok(16, -16.1),
                _ok(32, -16.2),
                _ok(64, -16.21, zero_cm=-40.0),
                _ok(128, -16.22, zero_cm=9.7, kept_cm=80.0),
                _ok(256, -16.23, zero_cm=-8.0, kept_cm=40.0),
            ]
            ipi = {
                harness.TEMPERATURES[0]: extended,
                harness.TEMPERATURES[1]: quiet,
            }
            info = {
                "M_ts": 3.0 * harness.MASS,
                "I_ts": 1.0,
                "omega_ts": [0.01],
                "E_ts": 0.01,
                "I_h2": 1.0,
                "omega_h2": 0.02,
            }
            harness.compare(spectral, ipi, info, out)
            stored = _rows_by_temperature(out)
            self.assertEqual(stored[0]["full_beads"], "256")
            self.assertEqual(stored[0]["bar_lo_beads"], "128")
            self.assertEqual(stored[0]["bar_lo_dropped_cm"], "9.700000")
            self.assertEqual(stored[0]["bar_hi_dropped_cm"], "-8.000000")
            self.assertEqual(stored[0]["kept_cm"], "40.000000")
            self.assertNotEqual(stored[0]["ipi_bar"], "")

    def test_every_guarded_step_can_fail(self):
        rows = [
            _ok(16, -1.0),
            _ok(32, -1.1),
            _ok(64, -1.2, zero_cm=-40.0),
            _ok(128, -1.3, zero_cm=-40.0),
            _ok(256, -1.4, zero_cm=-40.0),
            _ok(512, -1.5, zero_cm=-40.0),
        ]
        self.assertIsNone(harness.next_full_beads(rows))
        self.assertIsNone(harness.select_bar(rows))
        self.assertFalse(harness.sequence_converged(rows))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spectral = root / "spectral.csv"
            out = root / "comparison.csv"
            _spectral(spectral, harness.TEMPERATURES)
            ipi = {
                harness.TEMPERATURES[0]: rows,
                harness.TEMPERATURES[1]: rows,
            }
            table = harness.compare(spectral, ipi, {}, out)
            stored = _rows_by_temperature(out)
            self.assertTrue(all(row["success"] == "0" for row in stored))
            self.assertTrue(all(row["ipi_bar"] == "" for row in stored))
            self.assertTrue(all(record["success"] is False for record in table))

    def test_the_128_bead_guard_is_unchanged(self):
        self.assertEqual(harness.require_rigid_zeros(20.3), 20.3)
        with self.assertRaises(harness.DroppedModeError):
            harness.require_rigid_zeros(40.0)
        with self.assertRaises(harness.DroppedModeError):
            harness.require_rigid_zeros(-40.0)
        rows = [
            _ok(16, -16.1),
            _ok(32, -16.2),
            _ok(64, -16.21, zero_cm=5.0),
            _ok(128, -16.22, zero_cm=40.0),
        ]
        self.assertIsNone(harness.select_bar(rows))
        self.assertEqual(harness.next_full_beads(rows), 256)

    def test_a_loud_upper_endpoint_walks_the_ladder_to_512(self):
        rows = [
            _ok(16, -1.0),
            _ok(32, -1.1),
            _ok(64, -1.2, zero_cm=5.0),
            _ok(128, -1.3, zero_cm=-40.0),
        ]
        self.assertEqual(harness.next_full_beads(rows), 256)
        rows.append(_ok(256, -1.4, zero_cm=7.0))
        self.assertIsNone(harness.select_bar(rows))
        self.assertEqual(harness.next_full_beads(rows), 512)
        rows.append(_ok(512, -1.45, zero_cm=-6.0, kept_cm=30.0))
        self.assertIsNone(harness.next_full_beads(rows))
        chosen = harness.select_bar(rows)
        self.assertEqual((chosen["lo"], chosen["hi"]), (256, 512))
        self.assertAlmostEqual(chosen["width"], 0.05)
        self.assertTrue(harness.sequence_converged(rows))

    def test_the_ladder_runs_at_most_two_extra_rungs(self):
        zero_cm = {16: 50.0, 32: -60.0, 64: -40.0, 128: -40.0, 256: 7.0, 512: 6.0}
        calls = []

        def fake_run_ipi(work, temperature, n_half, frames, address, info):
            calls.append(2 * n_half)
            row = _ok(2 * n_half, -1.0 - n_half * 1e-3, zero_cm=zero_cm[2 * n_half])
            row["restart"] = f"{work}/RESTART"
            return row

        def fake_load(restart):
            return harness.np.zeros((int(restart.split("/n")[-1].split("/")[0]), 9))

        info = {"saddle": harness.np.zeros(9)}
        with mock.patch.object(harness, "run_ipi", fake_run_ipi), mock.patch.object(
            harness, "load_half_path", fake_load
        ):
            rows = harness.run_temperature("/tmp/unused", 300.0, info, "a")
        self.assertEqual(calls, [16, 32, 64, 128, 256, 512])
        chosen = harness.select_bar(rows)
        self.assertEqual((chosen["lo"], chosen["hi"]), (256, 512))

    def test_a_refused_256_endpoint_adds_no_further_rung(self):
        rows = [
            _ok(16, -1.0),
            _ok(32, -1.1),
            _ok(64, -1.2, zero_cm=5.0),
            _ok(128, -1.3, zero_cm=-40.0),
            _ok(256, -1.4, zero_cm=-40.0),
        ]
        self.assertIsNone(harness.next_full_beads(rows))
        self.assertIsNone(harness.select_bar(rows))
        self.assertFalse(harness.sequence_converged(rows))
        zero_cm = {16: 1.0, 32: 1.0, 64: 5.0, 128: -40.0, 256: -40.0}
        calls = []

        def fake_run_ipi(work, temperature, n_half, frames, address, info):
            calls.append(2 * n_half)
            row = _ok(2 * n_half, -1.0, zero_cm=zero_cm[2 * n_half])
            row["restart"] = f"{work}/RESTART"
            return row

        def fake_load(restart):
            return harness.np.zeros((int(restart.split("/n")[-1].split("/")[0]), 9))

        info = {"saddle": harness.np.zeros(9)}
        with mock.patch.object(harness, "run_ipi", fake_run_ipi), mock.patch.object(
            harness, "load_half_path", fake_load
        ):
            walked = harness.run_temperature("/tmp/unused", 300.0, info, "a")
        self.assertEqual(calls, [16, 32, 64, 128, 256])
        self.assertIsNone(harness.next_full_beads(walked))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spectral = root / "spectral.csv"
            out = root / "comparison.csv"
            _spectral(spectral, harness.TEMPERATURES)
            ipi = {
                harness.TEMPERATURES[0]: rows,
                harness.TEMPERATURES[1]: rows,
            }
            table = harness.compare(spectral, ipi, {}, out)
            stored = _rows_by_temperature(out)
            self.assertTrue(all(row["success"] == "0" for row in stored))
            self.assertTrue(all(row["ipi_bar"] == "" for row in stored))
            self.assertTrue(all(record["success"] is False for record in table))

    def _compare_top(self, top):
        rows = [
            _ok(16, -16.1),
            _ok(32, -16.2),
            _ok(64, -16.21, zero_cm=5.0),
            top,
        ]
        self.assertIsNotNone(harness.select_bar(rows))
        info = {
            "M_ts": 3.0 * harness.MASS,
            "I_ts": 1.0,
            "omega_ts": [0.01],
            "E_ts": 0.01,
            "I_h2": 1.0,
            "omega_h2": 0.02,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spectral = root / "spectral.csv"
            out = root / "comparison.csv"
            _spectral(spectral, harness.TEMPERATURES)
            ipi = {
                harness.TEMPERATURES[0]: rows,
                harness.TEMPERATURES[1]: rows,
            }
            table = harness.compare(spectral, ipi, info, out)
            return table, _rows_by_temperature(out)

    def _assert_incomplete(self, table, stored):
        blank = (
            "ln_k_spectral",
            "ln_k_ipi",
            "ipi_bar",
            "full_beads",
            "delta",
            "combined_bar",
            "ipi_forces",
            "ipi_wall_s",
            "ladder_forces",
            "ladder_wall_s",
            "bar_lo_beads",
            "bar_lo_dropped_cm",
            "bar_hi_dropped_cm",
            "kept_cm",
        )
        self.assertEqual(len(stored), len(harness.TEMPERATURES))
        for row in stored:
            self.assertEqual(row["success"], "0")
            for name in blank:
                self.assertEqual(row[name], "")
            self.assertNotEqual(row["spectral_bar"], "")
            self.assertNotEqual(row["spectral_forces"], "")
            self.assertNotEqual(row["spectral_hvps"], "")
            self.assertNotEqual(row["spectral_wall_s"], "")
        self.assertTrue(all(record["success"] is False for record in table))
        self.assertTrue(all(record["ipi_bar"] is None for record in table))

    def test_a_filled_compared_rung_records_a_full_row(self):
        _table, stored = self._compare_top(_ok(128, -16.22, zero_cm=9.7, kept_cm=40.0))
        for row in stored:
            self.assertEqual(row["full_beads"], "128")
            self.assertEqual(row["ipi_forces"], "10")
            self.assertEqual(row["kept_cm"], "40.000000")
            self.assertNotEqual(row["ipi_bar"], "")

    def test_a_blank_kept_mode_records_an_incomplete_row(self):
        table, stored = self._compare_top(_ok(128, -16.22, zero_cm=9.7, kept_cm=""))
        self._assert_incomplete(table, stored)

    def test_a_blank_driver_count_records_an_incomplete_row(self):
        counted = _ok(128, -16.22, zero_cm=9.7, kept_cm=40.0)
        counted["pes_calls"] = ""
        table, stored = self._compare_top(counted)
        self._assert_incomplete(table, stored)

    def test_a_nan_256_endpoint_adds_no_further_rung(self):
        rows = [
            _ok(16, -1.0),
            _ok(32, -1.1),
            _ok(64, -1.2, zero_cm=5.0),
            _ok(128, -1.3, zero_cm=-40.0),
            _ok(256, -1.4, zero_cm="nan"),
        ]
        self.assertIsNone(harness.next_full_beads(rows))
        self.assertIsNone(harness.select_bar(rows))
        self.assertFalse(harness.sequence_converged(rows))

    def test_help_states_the_success_rule(self):
        proc = subprocess.run(
            [sys.executable, str(Path(harness.__file__)), "--help"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("bead-doubling", proc.stdout)
        self.assertIn("H3IPI_EXTRA_TEMPS", proc.stdout)


if __name__ == "__main__":
    unittest.main()
