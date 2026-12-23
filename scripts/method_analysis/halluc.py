from load import *
import re
from math import comb
def sign_p(a,b):
    n=a+b; k=min(a,b); return min(1,2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1
J=flips()
INV=r'invent|imagin|nonexistent|non-existent|does not exist|doesn.t exist|hallucinat|fabricat|assum|made[- ]up|not (actually )?(present|there|in the image)|adds? (a|an|extra)|extra '
MISS=r'\bmiss|overlook|omit|ignor|fails? to (see|notice|mention)|never (notic|mention)|leaves? out|does not (see|notice)|skip'
for m in ['pai','vcd','vti']:
    for dirn in ['fixed','broken']:
        sel=[j for j in J if j['method']==m and j['direction']==dirn and j['primary']=='perception']
        inv=sum(bool(re.search(INV,j['difference'].lower())) for j in sel)
        mis=sum(bool(re.search(MISS,j['difference'].lower())) for j in sel)
        print(f'{m} {dirn:6s} perception n={len(sel):3d}  wrong side INVENTS {inv:3d} ({inv/len(sel):.0%})   MISSES {mis:3d} ({mis/len(sel):.0%})')
