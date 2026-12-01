"""One ncu raw csv (--page raw --csv) of one measured call as one line of numbers, for the release.

    python tools/ncurelease.py RAW.csv N [int]

Every kernel of the profiled range is summed (cuBLAS can launch more than one). Printed: kernels,
duration (ms), SM clock (GHz, the duration-weighted mean), FMA and tensor (IMMA) pipe use, DRAM
bytes, and the rate 2 N^3 / duration (TFLOPS, or tera-ops with `int`). No paths, no names of the
machine: only metrics.
"""
import csv
import sys

rows = list(csv.reader(open(sys.argv[1], encoding='utf-8', errors='replace')))
n = int(sys.argv[2])
unit_int = len(sys.argv) > 3 and sys.argv[3] == 'int'
h, units, data = rows[0], rows[1], [r for r in rows[2:] if len(r) == len(rows[0])]


def col(k):
    return h.index(k) if k in h else None


def val(r, k, scale_to=None):
    i = col(k)
    if i is None or r[i] in ('', 'n/a'):
        return None
    v = float(r[i].replace(',', ''))
    u = units[i]
    if scale_to == 'ms':
        v *= {'nsecond': 1e-6, 'usecond': 1e-3, 'msecond': 1.0, 'second': 1e3}.get(u, float('nan'))
    if scale_to == 'GHz':
        v *= {'hz': 1e-9, 'Khz': 1e-6, 'khz': 1e-6, 'Mhz': 1e-3, 'mhz': 1e-3, 'Ghz': 1.0, 'ghz': 1.0, 'cycle/nsecond': 1.0, 'cycle/usecond': 1e-3, 'cycle/second': 1e-9}.get(u, float('nan'))
    if scale_to == 'GB':
        v *= {'byte': 1e-9, 'Kbyte': 1e-6, 'Mbyte': 1e-3, 'Gbyte': 1.0}.get(u, float('nan'))
    return v


ms = [val(r, 'gpu__time_duration.sum', 'ms') for r in data]
total = sum(x for x in ms if x is not None)
clk = [val(r, 'smsp__cycles_elapsed.avg.per_second', 'GHz') for r in data]
clock = sum(c * t for c, t in zip(clk, ms) if c is not None and t is not None) / total
pick = lambda k: max((val(r, k) or 0.0) for r in data)
dram = sum((val(r, 'dram__bytes_read.sum', 'GB') or 0.0) for r in data)
rate = 2 * n ** 3 / (total * 1e-3) / 1e12
names = [r[col('Kernel Name')][:60] for r in data] if col('Kernel Name') is not None else []
print(f"kernels {len(data)}; duration {total:.6f} ms; SM clock {clock:.3f} GHz; "
      f"FMA pipe {pick('sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active'):.1f} %; "
      f"tensor pipe {pick('sm__pipe_tensor_op_imma_cycles_active.avg.pct_of_peak_sustained_active'):.1f} %; "
      f"DRAM read {dram:.3f} GB; {'tera-ops' if unit_int else 'TFLOPS'} {rate:.4f}; names {names}")
