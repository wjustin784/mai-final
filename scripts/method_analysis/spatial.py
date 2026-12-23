from load import *
import re
from math import comb
def sign_p(a,b):
    n=a+b; k=min(a,b); return min(1,2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1
L=load('doyouseeme'); b=L['baseline']
ids=[i for i in b if b[i]['meta']['category']=='visual_spatial']
info={}
bad=0
for i in ids:
    q=b[i]['question']; R_,C_,G=eval(b[i]['meta']['difficulty'])
    m=re.search(r'row (\d+), column (\d+)\).*?are there (right|left|up|down) of it',q)
    r,c,dr=int(m.group(1)),int(m.group(2)),m.group(3)
    if r>R_ or c>C_: bad+=1
    span={'right':C_-c,'left':c-1,'up':r-1,'down':R_-r}[dr]
    info[i]=dict(R=R_,C=C_,G=G,r=r,c=c,dir=dr,span=span,gold=float(b[i]['answer']))
print('n',len(ids),'positions outside assumed grid',bad)
print('gold>span (sanity, should be 0):',sum(v['gold']>v['span'] for v in info.values()))
def num(v):
    try: return float(v)
    except: return None
print('-- impossible answers (count > cells available in that direction)')
for m in M:
    imp=sum((num(L[m][i]['extracted']) or 0)>info[i]['span'] for i in ids); acc=sum(L[m][i]['correct'] for i in ids)
    print(f'  {m:8s} impossible {imp}/{len(ids)}  correct {acc}')
for m in ['pai','vcd','vti']:
    a=sum((num(L[m][i]['extracted']) or 0)>info[i]['span'] and not (num(b[i]['extracted']) or 0)>info[i]['span'] for i in ids)
    c=sum(not (num(L[m][i]['extracted']) or 0)>info[i]['span'] and (num(b[i]['extracted']) or 0)>info[i]['span'] for i in ids)
    print(f'  {m}: impossible only for method {a}, only for baseline {c}, p={sign_p(a,c):.2g}')
print('-- accuracy by grid size (rows*cols) and by direction')
for key,f in [('grid',lambda v:'small(<=18)' if v['R']*v['C']<=18 else ('mid(<=54)' if v['R']*v['C']<=54 else 'large(81)')),('dir',lambda v:v['dir']),('span',lambda v:'span<=2' if v['span']<=2 else ('3-5' if v['span']<=5 else '6+')),('ngrids',lambda v:v['G'])]:
    groups=collections.defaultdict(list)
    for i in ids: groups[f(info[i])].append(i)
    for g in sorted(groups,key=str):
        gi=groups[g]
        print(f'  {key}={g!s:12s} n={len(gi):3d} '+' '.join(f'{m}={sum(L[m][i]["correct"] for i in gi)}' for m in M))
