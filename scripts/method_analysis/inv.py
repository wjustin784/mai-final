from load import *
import re,statistics as st
from math import comb
def sign_p(a,b):
    n=a+b; k=min(a,b); return min(1,2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1
SH=['triangle','circle','square','octagon','hexagon','pentagon','star','cube','sphere','cylinder','cone','torus','diamond','heart','rectangle','cross','plus','rhombus','oval','arrow']
CO=['red','blue','green','yellow','black','white','purple','orange','pink','brown','gray','grey','cyan']
L=load('doyouseeme'); b=L['baseline']
cats=['color_and_shape_disambiguation','geometric_dataset','3D_color_and_shape_disambiguation','3D_shape_discrimination']
ids=[i for i in b if b[i]['meta']['category'] in cats]
def inv(resp,q):
    r=resp.lower(); ql=q.lower()
    others=[s for s in SH if re.search(r'\b'+s,r) and not re.search(r'\b'+s,ql)]
    return len(others)
for m in M:
    v=[inv(L[m][i]['response'],b[i]['question']) for i in ids]
    print(f'{m:8s} non-target shape types mentioned per response: mean {st.mean(v):.2f}; responses mentioning >=3 other shape types {sum(x>=3 for x in v)}/{len(v)}')
for m in ['pai','vcd']:
    hi=lo=0
    for i in ids:
        a,c=inv(b[i]['response'],b[i]['question']),inv(L[m][i]['response'],b[i]['question']); hi+=c>a; lo+=c<a
    print(f'{m}: mentions more other shapes than baseline {hi}, fewer {lo}, p={sign_p(hi,lo):.2g}')
    # does inventory predict error, within method
    big=[i for i in ids if inv(L[m][i]['response'],b[i]['question'])>=3]; small=[i for i in ids if inv(L[m][i]['response'],b[i]['question'])<3]
    print(f'   {m} accuracy: wide inventory (>=3 other shapes) {sum(L[m][i]["correct"] for i in big)}/{len(big)}, narrow {sum(L[m][i]["correct"] for i in small)}/{len(small)}')
big=[i for i in ids if inv(b[i]['response'],b[i]['question'])>=3]; small=[i for i in ids if inv(b[i]['response'],b[i]['question'])<3]
print(f'   baseline accuracy: wide {sum(b[i]["correct"] for i in big)}/{len(big)}, narrow {sum(b[i]["correct"] for i in small)}/{len(small)}')
# overcount by exactly +1 on single-target color_shape
cs=[i for i in b if b[i]['meta']['category']=='color_and_shape_disambiguation']
for m in M:
    e=[]
    for i in cs:
        try: e.append(float(L[m][i]['extracted'])-float(b[i]['answer']))
        except: pass
    print(f'{m:8s} color/shape count errors: +1 {sum(x==1 for x in e)}, >=+2 {sum(x>=2 for x in e)}, -1 {sum(x==-1 for x in e)}, <=-2 {sum(x<=-2 for x in e)}, no answer {len(cs)-len(e)}')
