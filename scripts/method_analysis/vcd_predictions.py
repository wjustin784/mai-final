"""Tests of predictions derived from VCD's mechanism: hedging, repetition, yes-bias."""
from load import *
import re,statistics as st
from math import comb
def sign_p(a,b):
    n=a+b; k=min(a,b); return min(1,2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1
HEDGE=re.compile(r"\b(appears?|seems?|likely|possibly|perhaps|probably|might|may|unclear|not clear|difficult to (see|tell|determine)|hard to (see|tell)|cannot (be )?determine|can't determine|ambiguous|uncertain|approximately|roughly)\b",re.I)
def rep_rate(r):
    lines=[l.strip() for l in r.split('\n') if len(l.strip())>15]
    if not lines: return 0
    return 1-len(set(lines))/len(lines)
def tri_rep(r):
    w=r.lower().split(); g=[tuple(w[i:i+4]) for i in range(len(w)-3)]
    return 1-len(set(g))/len(g) if g else 0
print('== P1 hedging (hedge words per 100 words) and P2 repetition')
for d in D+['gqa']:
    L=load(d,'results_gqa') if d=='gqa' else load(d); b=L['baseline']
    for m in ['pai','vcd']:
        h=lambda r:100*len(HEDGE.findall(r))/max(1,len(r.split()))
        hb=[h(b[i]['response']) for i in b]; hm=[h(L[m][i]['response']) for i in b]
        hi=sum(y>x for x,y in zip(hb,hm)); lo=sum(y<x for x,y in zip(hb,hm))
        rb=[tri_rep(b[i]['response']) for i in b]; rm=[tri_rep(L[m][i]['response']) for i in b]
        rhi=sum(y>x+0.01 for x,y in zip(rb,rm)); rlo=sum(y<x-0.01 for x,y in zip(rb,rm))
        tb=sum(x['truncated'] for x in b.values()); tm=sum(x['truncated'] for x in L[m].values())
        print(f'  {d:13s} {m}: hedges {st.mean(hb):.2f}->{st.mean(hm):.2f} (more {hi}/fewer {lo}, p={sign_p(hi,lo):.2g}) | repeated 4-grams {st.mean(rb):.3f}->{st.mean(rm):.3f} (more {rhi}/fewer {rlo}, p={sign_p(rhi,rlo):.2g}) | cut off {tb}->{tm}')
