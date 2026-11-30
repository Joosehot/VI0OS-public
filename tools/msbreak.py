"""Where a matmul launch's milliseconds go, from one ncu report (raw page, csv).

python tools/msbreak.py <raw.csv> [<raw.csv> ...]

Measured parts (ncu counters):
  - issued time: Duration x sm issue active (elapsed), split by the warp instructions issued
    (FFMA = thread FFMAs / 32, shared loads, LDGSTS, the rest = address math, branches, ...);
  - idle SM time (no block on the SM: the tail of the last wave, launch): Duration x (1 - elapsed
    / active issue ratio);
  - stalled time (an SM active, its schedulers issuing nothing): the rest.
The stalled time is split by the stall reasons' shares of the warp samples (smsp__average_warps_
issue_stalled_<reason>_per_issue_active, selected and not_selected left out). That split is an
ATTRIBUTION, not a measurement: a sampled warp state is not a lost cycle.
The FFMA count is checked against 8192^3 (ncu: thread FFMAs per elapsed cycle x average elapsed cycles).
"""
import csv
import sys

REASONS = ['dispatch_stall', 'no_instruction', 'barrier', 'wait', 'mio_throttle', 'short_scoreboard',
           'math_pipe_throttle', 'long_scoreboard', 'branch_resolving', 'misc', 'lg_throttle', 'drain',
           'membar', 'imc_miss', 'tex_throttle', 'sleeping']


def num(x):
    return float(x.replace(',', ''))


def one(path):
    r = list(csv.reader(open(path, encoding='utf-8', errors='replace')))
    h, v = r[0], r[2]
    g = lambda k: num(v[h.index(k)])
    dur = g('gpu__time_duration.sum')  # msecond in ncu's unit row
    cyc = g('smsp__cycles_elapsed.max') if 'smsp__cycles_elapsed.max' in h else g('sm__cycles_elapsed.max')
    insts = g('smsp__inst_executed.sum')
    ffma_threads = g('smsp__sass_thread_inst_executed_op_ffma_pred_on.sum.per_cycle_elapsed') * g('smsp__cycles_elapsed.avg')
    ffma = ffma_threads / 32
    lds = g('smsp__sass_inst_executed_op_shared_ld.sum')
    ldgsts = g('smsp__inst_executed_op_ldgsts.sum')
    other = insts - ffma - lds - ldgsts
    el, ac = g('sm__issue_active.avg.pct_of_peak_sustained_elapsed') / 100, g('smsp__issue_active.avg.pct_of_peak_sustained_active') / 100
    issued = dur * el
    active = el / ac
    idle = dur * (1 - active)
    stalled = dur - issued - idle
    w = {k: g(f'smsp__average_warps_issue_stalled_{k}_per_issue_active.ratio') for k in REASONS if f'smsp__average_warps_issue_stalled_{k}_per_issue_active.ratio' in h}
    tot = sum(w.values())
    rows = [('FFMA issue', issued * ffma / insts), ('LDS issue', issued * lds / insts), ('LDGSTS issue', issued * ldgsts / insts),
            ('other issue (address math, branches, ...)', issued * other / insts), ('idle SMs (tail, launch)', idle)]
    rows += [(f'stalled: {k} (attributed)', stalled * x / tot) for k, x in w.items()]
    tflops = 2 * 8192 ** 3 / (dur / 1e3) / 1e12
    clock = g('smsp__cycles_elapsed.avg.per_second') if 'smsp__cycles_elapsed.avg.per_second' in h else cyc / (dur / 1e3) / 1e9
    print(f'== {path}')
    print(f'Duration {dur:.2f} ms, {tflops:.3f} TFLOPS, clock {clock:.2f} GHz, {cyc / 1e6:.2f} M cycles; '
          f'thread FFMAs {ffma_threads:.4e} (8192^3 = {8192 ** 3:.4e}, ratio {ffma_threads / 8192 ** 3:.4f}); '
          f'waves {v[h.index("launch__waves_per_multiprocessor")]}')
    for name, ms in sorted(rows, key=lambda t: -t[1]):
        if ms >= 0.005:
            print(f'  {ms:7.2f} ms  {100 * ms / dur:5.1f} %  {name}')
    print(f'  (check: parts sum to {sum(m for _, m in rows):.2f} ms)')


for p in sys.argv[1:]:
    one(p)
