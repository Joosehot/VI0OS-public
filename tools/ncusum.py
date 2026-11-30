"""One ncu raw csv in a few lines: time, clock, cycles, tensor pipe, issue, DRAM, L2, conflicts, the top stall samples."""
import csv, sys
r = list(csv.reader(open(sys.argv[1], encoding='utf-8', errors='replace')))
h = r[0]
g = lambda k: r[2][h.index(k)] if k in h else 'n/a'
for k in ['gpu__time_duration.sum', 'smsp__cycles_elapsed.avg.per_second', 'sm__cycles_elapsed.max', 'sm__pipe_tensor_op_imma_cycles_active.avg.pct_of_peak_sustained_active',
          'smsp__issue_active.avg.pct_of_peak_sustained_active', 'sm__warps_active.avg.pct_of_peak_sustained_active', 'dram__bytes_read.sum', 'lts__t_sectors.sum',
          'l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum', 'smsp__inst_executed.sum', 'launch__occupancy_limit_shared_mem', 'launch__occupancy_limit_registers']:
    print(f"{k} {r[1][h.index(k)] if k in h else ''} {g(k)}")
t = float(g('gpu__time_duration.sum'))
print('tera-ops', round(2 * 8192**3 / (t * 1e-3) / 1e12, 3))
st = [(float(r[2][i]), k) for i, k in enumerate(h) if k.startswith('smsp__pcsamp_warps_issue_stalled_') and not k.endswith('not_issued')]
print('stalls:', ', '.join(f"{k.replace('smsp__pcsamp_warps_issue_stalled_', '')} {int(v)}" for v, k in sorted(st, reverse=True)[:8]))
