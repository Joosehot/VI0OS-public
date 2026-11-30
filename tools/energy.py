"""Joules a matmul from occupancy.ps1's logs: the sustained run's median launch time (GPU events)
x the mean board power over its load samples (nvidia-smi, every 100 ms, power above 100 W).

python tools/energy.py logs/ncu/occ-*        (every <tag>-own-* run in those folders)

Also from the same folder's ncu report: cycles, clock and DRAM bytes of the one ncu launch.
MEASURED parts: the median time and the power samples. The energy is their product: the power
samples are a mean over the whole sustained run (30 launches, a few seconds), not one launch.
"""
import csv
import glob
import os
import re
import statistics
import sys


def smi(path):
    r = list(csv.reader(open(path, encoding='utf-8', errors='replace')))[1:]
    p = []
    for x in r:
        try:
            w = float(x[1].split()[0])
            mhz = int(x[3].split()[0])
        except (ValueError, IndexError):
            continue
        if w > 100:
            p.append((w, mhz))
    return p


def raw(path):
    r = list(csv.reader(open(path, encoding='utf-8', errors='replace')))
    h, v = r[0], r[2]
    g = lambda k: float(v[h.index(k)].replace(',', '')) if k in h else float('nan')
    return g('smsp__cycles_elapsed.max') / 1e6, g('smsp__cycles_elapsed.avg.per_second'), g('dram__bytes_read.sum'), g('gpu__time_duration.sum')


rows = []
for d in sys.argv[1:]:
    for s in sorted(glob.glob(os.path.join(d, '*-own-sustained.txt'))):
        tag = os.path.basename(s)[:-len('-own-sustained.txt')]
        text = open(s, encoding='utf-8', errors='replace').read()
        m = re.search(r'median ([0-9.]+) ms', text)
        sm = os.path.join(d, f'{tag}-own-smi.csv')
        rw = os.path.join(d, f'{tag}-own-raw.csv')
        if not m or not os.path.exists(sm) or not os.path.exists(rw):
            continue
        p = smi(sm)
        if len(p) < 5:
            continue
        ms = float(m.group(1))
        w = statistics.mean(x for x, _ in p)
        cyc, ghz, dram, ncu_ms = raw(rw)
        rows.append((w * ms / 1e3, tag, os.path.basename(d), ms, w, len(p), statistics.median(x for _, x in p), ncu_ms, ghz, cyc, dram))

print(f"{'joules':>7} {'kernel':<16} {'folder':<22} {'median ms':>9} {'W mean':>7} {'n':>3} {'MHz':>5} | ncu: {'ms':>6} {'GHz':>5} {'M cyc':>7} {'DRAM GB':>7}")
for e, tag, d, ms, w, n, mhz, nms, ghz, cyc, dram in sorted(rows):
    print(f"{e:7.3f} {tag:<16} {d:<22} {ms:9.4f} {w:7.1f} {n:3d} {mhz:5.0f} | {nms:10.2f} {ghz:5.2f} {cyc:7.2f} {dram:7.3f}")
