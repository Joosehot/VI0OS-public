import csv, sys, re, collections
rows = list(csv.reader(open(sys.argv[1], encoding='utf-8', errors='replace')))
h = rows[1]; ix = {n: i for i, n in enumerate(h)}
agg = collections.defaultdict(lambda: [0, 0, 0, 0])
for r in rows[2:]:
    if len(r) < len(h): continue
    src = r[ix['Source']].strip(); op = re.sub(r'^@!?P\w+\s+', '', src).split(' ')[0]
    if not op.startswith(('LDS', 'STS')): continue
    m = re.search(r'\[(R\d+)', src); key = op + ' via ' + (m.group(1) if m else '?')
    a = agg[key]; a[0] += int(r[ix['Instructions Executed']] or 0); a[1] += int(r[ix['L1 Wavefronts Shared']] or 0); a[2] += int(r[ix['L1 Wavefronts Shared Ideal']] or 0); a[3] += 1
ffma = sum(int(r[ix['Instructions Executed']] or 0) for r in rows[2:] if len(r) >= len(h) and 'FFMA' in r[ix['Source']])
tw = 0
for k, (e, w, wi, n) in sorted(agg.items()):
    tw += w
    print(f'{k:22s} {n:4d} instr, executed {e:,}, wavefronts {w:,} ({w/e:.2f} per instr, ideal {wi/e:.2f})')
print(f'FFMA warp instructions {ffma:,}; shared wavefronts {tw:,}; wavefronts per FFMA {tw/ffma:.3f}')
print(f'per SM per cycle: FFMA warp-instr max 4 (128 lanes); shared wavefronts max 1 -> shared needs {4*tw/ffma:.2f} of the cycles the FFMAs need')
