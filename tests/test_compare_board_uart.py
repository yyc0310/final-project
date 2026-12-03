"""Exercise the UART comparison CLI without an FPGA or local captures."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/compare_board_uart.py"
SUMMARY = "========== Summary =========="
CLOCK = 65_000_000
CASE_CYCLES = (4_135_670_612, 4_136_108_904, 4_134_465_005,
               4_134_404_452, 4_135_865_084)


def timing(cycles, hz):
    return f"Cycles: {cycles}\nTime ({hz} Hz): {cycles * 1000 // hz} ms\n"


def capture(cycles, hz):
    cases = "".join(
        f"========== Running Test Case {case} ==========\n"
        f"[Status] public_test_{case}: ALL OUTPUTS PASS.\n"
        + timing(count, hz)
        for case, count in enumerate(cycles)
    )
    return f"main> \x1b[2J\x1b[H\n{cases}{SUMMARY}\nTotal PASS: {len(cycles)}\nTotal FAIL: 0\n"


def suite_capture(hz=CLOCK):
    return (capture(CASE_CYCLES, hz) + "\nTotal for 5 samples:\n"
            + timing(sum(CASE_CYCLES), hz))


def profile_capture(hz=CLOCK):
    return (capture((4_134_759_952,), hz) + "\nOperator profile (cycles and calls)\n"
            "SOFTMAX (8): 75453363\n")


class CompareBoardUartTest(unittest.TestCase):
    def compare(self, suite, profile):
        with tempfile.TemporaryDirectory() as directory:
            suite_log = Path(directory) / "t.log"
            profile_log = Path(directory) / "c.log"
            suite_log.write_bytes(suite.replace("\n", "\r\n").encode("utf-8"))
            profile_log.write_bytes(profile.replace("\n", "\r\n").encode("utf-8"))
            return subprocess.run(
                [sys.executable, str(SCRIPT), str(suite_log), str(profile_log)],
                capture_output=True, text=True, check=False,
            )

    def test_baseline_captures(self):
        result = self.compare(suite_capture(), profile_capture())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("5/5 PASS", result.stdout)
        self.assertIn("| 20,676,514,057 | 20,676,514,057 | +0.00% |", result.stdout)
        self.assertIn("| 75,453,363 | 75,453,363 | +0.00% |", result.stdout)
        self.assertIn("| 318.100216 | 318.100216 | +0.00% |", result.stdout)

    def test_changed_clock_changes_time_only(self):
        result = self.compare(suite_capture(70_000_000), profile_capture(70_000_000))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("| 20,676,514,057 | 20,676,514,057 | +0.00% |", result.stdout)
        self.assertIn("| 65,000,000 | 70,000,000 | 318.100216 | 295.378772 | -7.14% |",
                      result.stdout)

    def test_invalid_captures(self):
        suite = suite_capture()
        profile = profile_capture()
        scenarios = [
            ("cycle total", suite.replace("20676514057", "20676514058"), profile,
             "total cycles disagrees"),
            ("failure count", suite.replace("Total FAIL: 0", "Total FAIL: 1"), profile,
             "got 5 PASS and 1 FAIL"),
            ("failed case", suite.replace("public_test_4: ALL OUTPUTS PASS.",
                                         "public_test_4: FAILED."), profile,
             "case 4 did not pass"),
            ("Softmax call count", suite, profile.replace("SOFTMAX (8)", "SOFTMAX (7)"),
             "eight Softmax calls"),
            ("different clocks", suite, profile_capture(70_000_000),
             "different clock frequencies"),
            ("truncated run", suite.split(SUMMARY)[0], profile, "exactly one run summary"),
            ("duplicated run", suite + suite, profile, "exactly one run summary"),
        ]
        for name, suite_text, profile_text, error in scenarios:
            with self.subTest(name=name):
                result = self.compare(suite_text, profile_text)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(error, result.stderr)
                self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
