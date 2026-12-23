from load import *
import re,statistics as st
from math import comb
def sign_p(a,b):
    n=a+b; k=min(a,b); return min(1,2*sum(comb(n,i) for i in range(k+1))/2**n)
STOP=set('the a an of in to is are there how many what which and or with that this it its be as at by for from on'.split())
def toks(s): return [w for w in re.findall(r"[a-z0-9]+",s.lower())]
def ngrams(t,n): return set(tuple(t[i:i+n]) for i in range(len(t)-n+1))
def cov(q,r,n=3):
    Q=ngrams(toks(q),n); 
    if not Q: return None
    R=ngrams(toks(r),n); return len(Q&R)/len(Q)
for d in D:
    L=load(d); b=L['baseline']
    for m in ['pai','vcd','vti']:
        diffs=[];hi=lo=0; vals={mm:[] for mm in ['baseline',m]}
        for i in b:
            q=b[i]['question']
            cb,cm=cov(q,b[i]['response']),cov(q,L[m][i]['response'])
            if cb is None: continue
            vals['baseline'].append(cb); vals[m].append(cm)
            hi+=cm>cb; lo+=cm<cb
        print(f'{d:14s} {m}: question 3-gram coverage baseline {st.mean(vals["baseline"]):.2f} vs {m} {st.mean(vals[m]):.2f}; {m} higher {hi} lower {lo} p={sign_p(hi,lo):.2g}')
