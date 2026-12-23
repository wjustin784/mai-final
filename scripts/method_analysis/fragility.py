"""Break rate of baseline-correct answers, split by Decision's sound/lucky verdict. Run from anywhere."""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
from math import comb
from mmdiag.judge import error_key, load_judgments, load_runs
def fisher(a,b,c,d):
    n=a+b+c+d; r1=a+b; c1=a+c
    p=lambda x: comb(r1,x)*comb(n-r1,c1-x)/comb(n,c1); p0=p(a)
    return sum(p(x) for x in range(max(0,c1-(n-r1)),min(r1,c1)+1) if p(x)<=p0+1e-12)
V=load_judgments(os.path.join(ROOT,'errors','gemini-decision-2-correct'))
tot={m:[0,0,0,0] for m in ['pai','vcd','vti']}
for ds in ['visualpuzzles','doyouseeme','mathvision']:
    runs=load_runs(os.path.join(ROOT,'results'),ds); b=runs['baseline']
    for m in tot:
        t=[0,0,0,0]
        for q,r in b.items():
            if not r['correct'] or r['truncated'] or error_key(r) not in V: continue
            broke=not runs[m][q]['correct']; k=0 if V[error_key(r)]['primary']=='sound' else 2
            t[k+(0 if broke else 1)]+=1
        tot[m]=[x+y for x,y in zip(tot[m],t)]
        print(f'{ds:13s} {m}: breaks sound {t[0]}/{t[0]+t[1]}, lucky {t[2]}/{t[2]+t[3]}')
for m,t in tot.items():
    print(f'ALL {m}: sound {t[0]}/{t[0]+t[1]} ({t[0]/(t[0]+t[1]):.0%}) vs lucky {t[2]}/{t[2]+t[3]} ({t[2]/(t[2]+t[3]):.0%}), Fisher p={fisher(*t):.2g}')
