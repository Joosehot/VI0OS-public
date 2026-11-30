"""Joules a matmul from scripts/run_energy.ps1's logs: in each kernel's smi.csv (power.draw.instant
every 50 ms), the run is the stretch of samples above 100 W; its first and last 10 % are left out
(ramp up and down), the rest is the plateau. Joules a matmul = plateau mean W x the median launch
time (ncuhost, GPU events, 300 launches)."""
import csv, re, statistics, sys, os
for sub in sys.argv[1:]:
    rows = []
    for x in csv.reader(open(os.path.join(sub, 'smi.csv'), encoding='utf-8', errors='replace')):
        try:
            rows.append((float(x[1]), int(x[2]), int(x[3])))
        except (ValueError, IndexError):
            pass
    idx = [i for i, r in enumerate(rows) if r[0] > 100]
    run = rows[idx[0]: idx[-1] + 1]
    cut = len(run) // 10
    plat = run[cut: len(run) - cut]
    txt = open(os.path.join(sub, 'ncuhost.txt'), encoding='utf-8', errors='replace').read()
    ms = float(re.search(r'median ([0-9.]+) ms', txt).group(1))
    w = statistics.mean(p[0] for p in plat)
    print(f"{os.path.basename(sub):<16} median {ms:.4f} ms = {2 * 8192**3 / (ms / 1e3) / 1e12:.3f} TFLOPS sustained; "
          f"run {len(run)} samples ({len(run) * 0.05:.1f} s), plateau {len(plat)}: {w:.1f} W (sd {statistics.pstdev(p[0] for p in plat):.1f}), "
          f"clock median {statistics.median(p[1] for p in plat):.0f} MHz, temp max {max(p[2] for p in plat)} C; {w * ms / 1e3:.3f} J a matmul")
