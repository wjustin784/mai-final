from load import *
import re,statistics as st
from math import comb
def sign_p(a,b):
    n=a+b; k=min(a,b); return min(1,2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1
VIS=['triangle','circle','square','octagon','hexagon','pentagon','star','cube','sphere','cylinder','cone','diamond','rectangle','cross','arrow','line','dot','grid','shaded','red','blue','green','yellow','black','white','purple','orange','gray','grey','left','right','top','bottom','above','below','corner','center','centre']
def vis(r): r=r.lower(); return sum(1 for w in VIS if re.search(r'\b'+w,r))
def pre_reason_len(r):
    # length of text before first reasoning marker
    m=re.search(r'(?i)(reason|therefore|thus|so,|pattern|step 2|2\.)',r); return len((r[:m.start()] if m else r).split())
for res,ds in [('results',D),('results_facts_all',['visualpuzzles','mathvision'])]:
    for d in ds:
        L=load(d,res); b=L['baseline']
        out=[]
        for m in ['pai','vcd']:
            hi=lo=0
            for i in b:
                a,c=vis(b[i]['response']),vis(L[m][i]['response']); hi+=c>a; lo+=c<a
            out.append(f'{m}: more visual-term types {hi}, fewer {lo}, p={sign_p(hi,lo):.2g}')
        print(f'{res[:12]:12s} {d:13s} mean types base {st.mean(vis(x["response"]) for x in b.values()):.1f} pai {st.mean(vis(x["response"]) for x in L["pai"].values()):.1f} | '+' | '.join(out))
