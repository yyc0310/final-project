#!/usr/bin/env python3
"""Verify Arty A7 UART captures and compare cycles with the pre-merge baseline."""

import argparse
from pathlib import Path
import re


BASELINE_TAG = "team-v1.0-pre-merge-performance-baseline"
BASELINE_HZ = 65_000_000
BASELINE_TOTAL = 20_676_514_057
BASELINE_SOFTMAX = 75_453_363

ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
CASE_HEADER = re.compile(r"^========== Running Test Case ([0-9]+) ==========$", re.M)
SUMMARY_HEADER = "========== Summary =========="


def unique_match(pattern, text, label):
    matches = list(re.finditer(pattern, text, re.M))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {label}, found {len(matches)}")
    return matches[0]


def measurement(text):
    cycles = int(unique_match(r"^Cycles: ([0-9]+)$", text, "cycle count")[1])
    hz = int(unique_match(r"^Time \(([0-9]+) Hz\): [0-9]+ ms$", text, "clock")[1])
    if cycles <= 0 or hz <= 0:
        raise ValueError("cycles and clock must be positive")
    return cycles, hz


def parse_run(text, count):
    sections = text.split(SUMMARY_HEADER)
    if len(sections) != 2:
        raise ValueError("capture must contain exactly one run summary")
    body, summary = sections
    cases = list(CASE_HEADER.finditer(body))
    if [int(case[1]) for case in cases] != list(range(count)):
        raise ValueError(f"expected public cases 0 through {count - 1} in order")
    passes = int(unique_match(r"^Total PASS: ([0-9]+)$", summary, "pass count")[1])
    fails = int(unique_match(r"^Total FAIL: ([0-9]+)$", summary, "fail count")[1])
    if (passes, fails) != (count, 0):
        raise ValueError(f"expected {count} PASS and 0 FAIL, got {passes} PASS and {fails} FAIL")

    readings = []
    for index, case in enumerate(cases):
        end = cases[index + 1].start() if index + 1 < count else len(body)
        block = body[case.end():end]
        status = unique_match(r"^\[Status\] (.*)$", block, f"case {index} status")[1]
        if status != f"public_test_{index}: ALL OUTPUTS PASS.":
            raise ValueError(f"case {index} did not pass its golden check")
        readings.append(measurement(block))
    return readings, summary


def parse_total(text):
    readings, summary = parse_run(text, 5)
    samples = int(unique_match(r"^Total for ([0-9]+) samples:$", summary, "sample total")[1])
    total, hz = measurement(summary)
    if samples != 5 or total != sum(cycles for cycles, _ in readings):
        raise ValueError("reported sample count or total cycles disagrees with the five cases")
    if any(case_hz != hz for _, case_hz in readings):
        raise ValueError("case clocks disagree with the summary clock")
    return total, hz


def parse_softmax(text):
    readings, summary = parse_run(text, 1)
    header = unique_match(r"^Operator profile \(cycles and calls\)$", summary, "operator profile")
    match = unique_match(r"^SOFTMAX \(([0-9]+)\): ([0-9]+)$",
                         summary[header.end():], "Softmax profile entry")
    calls, cycles = map(int, match.groups())
    if calls != 8 or not 0 < cycles <= readings[0][0]:
        raise ValueError("expected eight Softmax calls with a valid cycle count")
    return cycles, readings[0][1]


def read_capture(path, parse):
    try:
        text = ANSI_ESCAPE.sub("", path.read_text(encoding="utf-8", errors="replace"))
        return parse(text)
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def table_row(label, baseline, current, hz):
    baseline_time = baseline / BASELINE_HZ
    current_time = current / hz
    cycle_delta = current / baseline - 1
    time_delta = current_time / baseline_time - 1
    return (f"| {label} | {baseline:,} | {current:,} | {cycle_delta:+.2%} | "
            f"{BASELINE_HZ:,} | {hz:,} | {baseline_time:.6f} | "
            f"{current_time:.6f} | {time_delta:+.2%} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("t_log", type=Path, help="capture containing one menu t run")
    parser.add_argument("c_log", type=Path, help="capture containing one menu c run")
    args = parser.parse_args()

    try:
        total, total_hz = read_capture(args.t_log, parse_total)
        softmax, profile_hz = read_capture(args.c_log, parse_softmax)
        if total_hz != profile_hz:
            raise ValueError("menu t and c captures report different clock frequencies")
    except ValueError as error:
        parser.exit(1, f"error: {error}\n")

    print(f"Board validation against `{BASELINE_TAG}`\n")
    print("Golden checks: menu `t` 5/5 PASS and menu `c` case 0 PASS.")
    print("Negative changes indicate lower cycles or elapsed time.\n")
    print("| Measurement | Baseline cycles | New cycles | Cycle change | "
          "Baseline Hz | New Hz | Baseline s | New s | Time change |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    print(table_row("End-to-end inference (5 cases)", BASELINE_TOTAL, total, total_hz))
    print(table_row("Softmax (case 0, 8 calls)", BASELINE_SOFTMAX, softmax, profile_hz))


if __name__ == "__main__":
    main()
