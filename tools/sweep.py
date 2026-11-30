"""Summary of an occupancy.ps1 run (logs/ncu/occ-*): for each variant, the champion's measurement
(ncu, one launch, the card's own clock: 2 x 8192^3 / Duration), cycles, SM clock, registers,
shared memory, blocks per SM, local (spill) traffic, the top 3 stalls, and over the sustained run
the median teraflops, power and clock (nvidia-smi samples above 100 W, mean) and teraflops per watt.

    python tools/sweep.py logs/ncu/occ-<time>
"""
import csv, re, statistics as st, sys, pathlib

d = pathlib.Path(sys.argv[1])
FLOP = 2 * 8192 ** 3
def _champion():
    """The champion's TFLOPS from CLAUDE.md's champion line (2026-11-30: it was a constant here,
    set by hand after every new champion; a stale value would give wrong differences)."""
    import pathlib, re
    text = (pathlib.Path(__file__).resolve().parent.parent / "CLAUDE.md").read_text(encoding="utf-8")
    line = next(l for l in text.splitlines() if l.startswith("1. The official champion"))
    m = re.search(r"\): ([0-9]+\.[0-9]+) TFLOPS at 8192x8192", line)
    if not m:
        raise SystemExit("sweep.py: no 'N TFLOPS at 8192x8192' in CLAUDE.md's champion line")
    return float(m.group(1))


CHAMPION = _champion()
rows = []
for raw in sorted(d.glob('*-own-raw.csv')):
    tag = raw.name[:-len('-own-raw.csv')]
    r = list(csv.reader(open(raw, encoding='utf-8', errors='replace')))
    h, u, v = r[0], r[1], r[2]
    m = dict(zip(h, v))
    unit = dict(zip(h, u))
    def num(k):
        x = m.get(k, '').replace(',', '')
        try:
            return float(x)
        except ValueError:
            return None
    dur = num('gpu__time_duration.sum')
    dur_ms = dur / 1e6 if unit.get('gpu__time_duration.sum') == 'nsecond' else dur / 1e3 if unit.get('gpu__time_duration.sum') == 'usecond' else dur
    stalls = {k.split('stalled_')[1].split('_per_issue')[0]: num(k) for k in h if re.match(r'smsp__average_warps_issue_stalled_.*_per_issue_active\.ratio$', k)}
    stalls.pop('selected', None)
    top = sorted(((v, k) for k, v in stalls.items() if v), reverse=True)[:3]
    sus = (d / f'{tag}-own-sustained.txt').read_text(errors='replace')
    ms = re.search(r'teraflops at the median ([0-9.]+)', sus)
    smi = [x for x in list(csv.reader(open(d / f'{tag}-own-smi.csv')))[1:] if len(x) >= 6 and 'W' in x[1]]
    b = [(float(x[1].split()[0]), float(x[3].split()[0])) for x in smi]
    b = [x for x in b if x[0] > 100]
    w = st.mean(p for p, _ in b) if b else None
    mhz = st.mean(c for _, c in b) if b else None
    med = float(ms.group(1)) if ms else None
    ok = 'RIGHT' in (d / f'{tag}-own-ncu.txt').read_text(errors='replace')
    # The duration as the details page prints it (as the champion's 19.8396 was computed).
    dm = re.search(r'^\s+Duration\s+(\w+)\s+([0-9.,]+)', (d / f'{tag}-own-details.txt').read_text(errors='replace'), re.M)
    if dm:
        dur_ms = float(dm.group(2).replace(',', '')) * {'msecond': 1, 'usecond': 1e-3, 'second': 1e3}[dm.group(1)]
    tf = FLOP / (dur_ms / 1e3) / 1e12 if dur_ms else None
    rows.append(dict(tag=tag, ok=ok, tf=tf, ghz=num('smsp__cycles_elapsed.avg.per_second') or num('sm__cycles_elapsed.avg.per_second'),
                     cyc=num('sm__cycles_elapsed.max'), regs=num('launch__registers_per_thread'),
                     shared=num('launch__shared_mem_per_block_dynamic'), bps=min(v for v in (num('launch__occupancy_limit_registers'), num('launch__occupancy_limit_shared_mem'), num('launch__occupancy_limit_warps')) if v is not None),
                     local=num('l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum'), dram=num('dram__bytes_read.sum'),
                     top=top, med=med, w=w, mhz=mhz, tpw=med / w if med and w else None))
rows.sort(key=lambda x: -(x['tf'] or 0))
print(f"{'variant':24s} {'ok':5s} {'TFLOPS':>8s} {'%peak':>6s} {'vs ch':>7s} {'clock':>6s} {'Mcyc':>7s} {'regs':>4s} {'sh KB':>7s} {'blk/SM':>6s} {'spill':>5s} {'DRAM GB':>7s} {'30-run':>7s} {'W':>6s} {'MHz':>5s} {'TF/W':>6s}  top stalls")
for x in rows:
    f = lambda v, fmt: (fmt % v) if v is not None else '-'
    print(f"{x['tag']:24s} {'RIGHT' if x['ok'] else 'NO':5s} {f(x['tf'], '%8.4f')} {f(x['tf'] and 100 * x['tf'] / 29.15, '%6.2f')} {f(x['tf'] and x['tf'] - CHAMPION, '%+7.4f')} "
          f"{f(x['ghz'], '%6.2f')} {f(x['cyc'] and x['cyc'] / 1e6, '%7.1f')} {f(x['regs'], '%4.0f')} {f(x['shared'], '%7.1f')} {f(x['bps'], '%6.0f')} {f(x['local'], '%5.0f')} "
          f"{f(x['dram'], '%7.3f')} {f(x['med'], '%7.4f')} {f(x['w'], '%6.1f')} {f(x['mhz'], '%5.0f')} {f(x['tpw'], '%6.4f')}  " + ', '.join(f"{k} {v:.3f}" for v, k in x['top']))
