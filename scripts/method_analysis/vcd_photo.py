"""P6: VCD should act more on natural photos (noise destroys texture) than on clean diagrams."""
from load import *
import re,statistics as st
from math import comb
def fisher(a,b,c,d):
    n=a+b+c+d; r1=a+b; c1=a+c
    p=lambda x: comb(r1,x)*comb(n-r1,c1-x)/comb(n,c1); p0=p(a)
    return sum(p(x) for x in range(max(0,c1-(n-r1)),min(r1,c1)+1) if p(x)<=p0+1e-12)
HEDGE=re.compile(r"\b(appears?|seems?|likely|possibly|perhaps|probably|might|may|unclear|not clear|difficult to (see|tell|determine)|hard to (see|tell))\b",re.I)
def firstdiff(a,b):
    for k in range(min(len(a),len(b))):
        if a[k]!=b[k]: return k
    return min(len(a),len(b))
L=load('visualpuzzles'); b=L['baseline']
groups={'photos (analogical)':[i for i in b if b[i]['meta']['category']=='analogical'],
        'diagrams (other 4)':[i for i in b if b[i]['meta']['category']!='analogical']}
res={}
for m in ['pai','vcd']:
    for g,ids in groups.items():
        ch=sum(str(L[m][i]['extracted'])!=str(b[i]['extracted']) for i in ids)
        fd=st.median(len(b[i]['response'][:firstdiff(b[i]['response'],L[m][i]['response'])].split()) for i in ids)
        hb=st.mean(100*len(HEDGE.findall(b[i]['response']))/len(b[i]['response'].split()) for i in ids)
        hm=st.mean(100*len(HEDGE.findall(L[m][i]['response']))/len(L[m][i]['response'].split()) for i in ids)
        res[(m,g)]=(ch,len(ids))
        print(f'{m} {g:20s} n={len(ids):3d} answer changed {ch} ({ch/len(ids):.0%}), median words before first difference {fd:.0f}, hedges/100w {hb:.2f}->{hm:.2f}')
    (a,n1),(c,n2)=res[(m,'photos (analogical)')],res[(m,'diagrams (other 4)')]
    print(f'   {m}: answer-change rate photos vs diagrams Fisher p={fisher(a,n1-a,c,n2-c):.2g}')
