from load import *
import re
from math import comb
def sign_p(a,b):
    n=a+b; k=min(a,b); return min(1,2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1
F=json.load(open(R+'/facts/facts_all.json'))
def cw(s): return set(w for w in re.findall(r'[a-z]{4,}',s.lower()))
def jac(a,b): A,B=cw(a),cw(b); return len(A&B)/max(1,len(A|B))
for m in M:
    same=n=0; js=[]
    for d in ['visualpuzzles','mathvision']:
        Lf=load(d,'results_facts_all'); L0=load(d)
        for i in Lf[m]:
            if i not in F or i not in L0[m]: continue
            a0,a1=L0[m][i]['extracted'],Lf[m][i]['extracted']; n+=1; same+= (a0==a1 and a0 is not None)
            js.append(jac(L0[m][i]['response'],Lf[m][i]['response']))
    import statistics as st
    print(f'{m:8s} answer unchanged after adding facts {same}/{n} ({same/n:.0%}); response word overlap with its own no-facts response {st.mean(js):.2f}')
# paired: PAI unchanged & baseline changed vs reverse
for m in ['pai','vcd','vti']:
    a=c=0
    for d in ['visualpuzzles','mathvision']:
        Lf=load(d,'results_facts_all'); L0=load(d)
        for i in Lf[m]:
            if i not in F: continue
            sb=L0['baseline'][i]['extracted']==Lf['baseline'][i]['extracted']; sm=L0[m][i]['extracted']==Lf[m][i]['extracted']
            a+= sm and not sb; c+= sb and not sm
    print(f'{m}: keeps its old answer while baseline changes {a}, reverse {c}, p={sign_p(a,c):.2g}')
