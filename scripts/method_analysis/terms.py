from load import *
import re
from math import comb
def sign_p(a,b):
    n=a+b; k=min(a,b); return min(1,2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1
SH=['triangle','circle','square','octagon','hexagon','pentagon','star','cube','sphere','cylinder','cone','torus','diamond','heart','rectangle','arrow','cross']
CO=['red','blue','green','yellow','black','white','purple','orange','pink','brown','gray','grey','cyan']
DIR={'right':['right'],'left':['left'],'up':['up','above','top'],'down':['down','below','bottom']}
L=load('doyouseeme'); b=L['baseline']
def terms(q):
    ql=q.lower(); t=[]
    for s in SH:
        if re.search(r'\b'+s+"s?'?s?\\b",ql): t.append((s,[s]))
    for c in CO:
        if re.search(r'\b'+c+r'\b',ql): t.append((c,[c]))
    m=re.search(r'how many (.+?) are there (right|left|up|down) of it',ql)
    if m: t.append((m.group(2),DIR[m.group(2)]))
    if 'same row' in ql: t.append(('row',['row']))
    if 'same column' in ql: t.append(('column',['column']))
    return t
def hit(resp,syn): r=resp.lower(); return any(re.search(r'\b'+s,r) for s in syn)
cats=['visual_spatial','color_and_shape_disambiguation','geometric_dataset','3D_color_and_shape_disambiguation','3D_shape_discrimination','3D_visual_spatial']
ids=[i for i in b if b[i]['meta']['category'] in cats]
print('questions',len(ids))
for m in M:
    tot=miss=0; qmiss=0
    for i in ids:
        T=terms(b[i]['question']); 
        if not T: continue
        mm=[k for k,syn in T if not hit(L[m][i]['response'],syn)]
        tot+=len(T); miss+=len(mm); qmiss+=bool(mm)
    print(f'{m:8s} terms missing {miss}/{tot}  questions with any missing term {qmiss}')
# paired + link to correctness
for m in ['pai','vcd','vti']:
    a=c=0; acc={True:[0,0],False:[0,0]}
    for i in ids:
        T=terms(b[i]['question'])
        if not T: continue
        mb=any(not hit(b[i]['response'],s) for k,s in T); mm=any(not hit(L[m][i]['response'],s) for k,s in T)
        a+= mm and not mb; c+= mb and not mm
        acc[mm][0]+=L[m][i]['correct']; acc[mm][1]+=1
    print(f'{m}: drops a term baseline kept {a}, reverse {c}, p={sign_p(a,c):.2g}; {m} accuracy when a term is missing {acc[True][0]}/{acc[True][1]}, when all present {acc[False][0]}/{acc[False][1]}')
