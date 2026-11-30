"""Stall samples by an instruction's slot in its 128-byte line (address / 16 % 8), from a saved
Nsight Compute report's source page.

2026-11-30: the champion's idle cycles all sat on slot 0 (no_instruction 3.01 %, not_selected
33.69 %; docs/NSIGHT.md). This prints the same table for any report, to see whether a change
(a shorter loop, padding, the stay bit at line ends) moves them.

    python tools/slots.py logs/ncu/occ-.../NAME-own.ncu-rep [more reports]
"""
import csv
import io
import subprocess
import sys

NCU = r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2024.1.0\ncu.bat"
KEYS = ["stall_no_inst", "stall_not_selected", "stall_dispatch", "stall_selected"]


def table(rep):
    out = subprocess.run([NCU, "--import", rep, "--page", "source", "--print-source", "sass", "--csv"],
                         capture_output=True, text=True, errors="replace").stdout
    rows = list(csv.reader(io.StringIO(out)))
    head = next(i for i, r in enumerate(rows) if r and r[0] == "Address")
    h = rows[head]
    ix = {n: i for i, n in enumerate(h)}

    def num(r, n):
        try:
            return float(r[ix[n]].replace(",", ""))
        except (ValueError, KeyError, IndexError):
            return 0.0

    data = [r for r in rows[head + 1:] if r and r[0].startswith("0x")]
    total = sum(num(r, "Warp Stall Sampling (All Samples)") for r in data)
    slots = [{k: 0.0 for k in KEYS} for _ in range(8)]
    for r in data:
        s = (int(r[ix["Address"]], 16) // 16) % 8
        for k in KEYS:
            slots[s][k] += num(r, k)
    print(rep)
    print("slot  " + "  ".join(f"{k[6:]:>12}" for k in KEYS) + "   (% of all samples)")
    for s in range(8):
        print(f"{s:>4}  " + "  ".join(f"{100 * slots[s][k] / total:12.2f}" for k in KEYS))


if __name__ == "__main__":
    for rep in sys.argv[1:]:
        table(rep)
