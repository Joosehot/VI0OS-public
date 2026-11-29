import csv, sys, re, collections
rows = list(csv.reader(open(sys.argv[1], encoding='utf-8', errors='replace')))
h = rows[1]; data = rows[2:]
ix = {n: i for i, n in enumerate(h)}
stalls = [n for n in h if n.startswith('stall_') and 'Not Issued' not in n]
recs = []
for r in data:
    if len(r) < len(h): continue
    src = r[ix['Source']].strip()
    op = re.sub(r'^@!?P\w+\s+', '', src).split(' ')[0]
    recs.append(dict(addr=int(r[ix['Address']], 16), src=src, op=op, samples=int(r[ix['Warp Stall Sampling (All Samples)']] or 0),
                     ex=int(r[ix['Instructions Executed']] or 0), st={s: int(r[ix[s]] or 0) for s in stalls}))
# regions: find backward branches
base = recs[0]['addr']
loops = []
for i, x in enumerate(recs):
    m = re.match(r'(@!?P\d\s+)?BRA\s+`?\(?\.?L?_?x?_?(0x[0-9a-f]+)', x['src'])
    m = re.search(r'BRA\s+(?:\S+\s+)?`?\(?(0x[0-9a-f]+)', x['src'])
    if m:
        t = int(m.group(1), 16)
        tgt = base + t if t < base else t
        j = next((k for k, y in enumerate(recs) if y['addr'] == tgt), None)
        if j is not None and j <= i: loops.append((j, i))
print('back branches (start..end index):', loops, 'of', len(recs), 'instructions')
tot = sum(x['samples'] for x in recs); totex = sum(x['ex'] for x in recs)
print(f'total samples {tot}, instructions executed {totex}')
def region(i):
    for n, (a, z) in enumerate(sorted(loops, key=lambda t: t[1]-t[0])):
        if a <= i <= z: return f'loop{n}[{a}..{z}]'
    return 'outside loops'
by = collections.defaultdict(lambda: [0, 0, collections.Counter()])
byop = collections.defaultdict(lambda: [0, 0, collections.Counter()])
for i, x in enumerate(recs):
    for d, k in ((by, region(i)), (byop, x['op'].split('.')[0])):
        d[k][0] += x['samples']; d[k][1] += x['ex']; d[k][2].update(x['st'])
def show(d, title):
    print('\n==', title)
    for k, (s, e, c) in sorted(d.items(), key=lambda t: -t[1][0]):
        top = ', '.join(f"{n[6:]} {100*v/tot:.1f}%" for n, v in c.most_common(4) if v)
        print(f'{k:28s} samples {100*s/tot:5.1f}%  instructions {100*e/totex:5.1f}%  | {top}')
show(by, 'by region (share of all warp samples = share of warp time)')
show(byop, 'by opcode')
print('\n== top 15 instructions by samples')
for i, x in sorted(enumerate(recs), key=lambda t: -t[1]['samples'])[:15]:
    top = ', '.join(f"{n[6:]} {v}" for n, v in collections.Counter(x['st']).most_common(3) if v)
    print(f"{i:5d} {100*x['samples']/tot:5.2f}%  {x['src'][:60]:60s} {top}")
