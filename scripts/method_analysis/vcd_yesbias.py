"""P3: does VCD reduce default 'yes' answers on GQA yes/no questions (and existence questions)?"""
from load import *
import re
from math import comb
def sign_p(a,b):
    n=a+b; k=min(a,b); return min(1,2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1
L=load('gqa','results_gqa'); b=L['baseline']
def yn(x):
    t=str(x['extracted'] or '').strip().lower()
    if re.match(r'^(yes|yeah|true)\b',t): return 'yes'
    if re.match(r'^(no|false)\b',t): return 'no'
    if re.search(r'\byes\b',t) and not re.search(r'\bno\b',t): return 'yes'
    if re.search(r'\bno\b|\bnot\b',t) and not re.search(r'\byes\b',t): return 'no'
    return None
ids=[i for i in b if str(b[i]['answer']).lower() in ('yes','no')]
exist=[i for i in ids if any(s['operation'].startswith('exist') for s in b[i]['meta']['semantic'])]
for name,sel in [('all yes/no',ids),('existence ("is there...")',exist)]:
    print(f'== {name}: n={len(sel)}, gold yes {sum(b[i]["answer"].lower()=="yes" for i in sel)}')
    for m in M:
        p=[yn(L[m][i]) for i in sel]
        g=[b[i]['answer'].lower() for i in sel]
        fy=sum(pp=='yes' and gg=='no' for pp,gg in zip(p,g)); fn=sum(pp=='no' and gg=='yes' for pp,gg in zip(p,g))
        print(f'   {m:8s} says yes {sum(x=="yes" for x in p):3d}  unparsed {sum(x is None for x in p)}  false yes {fy:3d} / gold-no {g.count("no")}  false no {fn:3d} / gold-yes {g.count("yes")}  correct {sum(L[m][i]["correct"] for i in sel)}')
    for m in ['pai','vcd']:
        toY=sum(yn(b[i])=='no' and yn(L[m][i])=='yes' for i in sel); toN=sum(yn(b[i])=='yes' and yn(L[m][i])=='no' for i in sel)
        print(f'   {m}: switches no->yes {toY}, yes->no {toN}, p={sign_p(toY,toN):.2g}')
