"""P4/P5: fine detail (numbers/labels, small parts) vs coarse attributes (colour)."""
from load import *
import re
from math import comb
def fisher(a,b,c,d):
    n=a+b+c+d; r1=a+b; c1=a+c
    p=lambda x: comb(r1,x)*comb(n-r1,c1-x)/comb(n,c1); p0=p(a)
    return sum(p(x) for x in range(max(0,c1-(n-r1)),min(r1,c1)+1) if p(x)<=p0+1e-12)
F=json.load(open(R+'/facts/facts_all.json'))
SMALL=re.compile(r'\b(small|tiny|thin|dot|dots|inner|inside|label(l)?ed|digit|number|written|arrow|tick)\b',re.I)
print('== 222 baseline perception failures: fixed by method WITHOUT facts, split by fact content')
for name,f in [('facts contain digits (labels/numbers in image)',lambda i:bool(re.search(r'\d',' '.join(F[i])))),
               ('facts mention small/thin/inner/labels/dots',lambda i:bool(SMALL.search(' '.join(F[i]))))]:
    for m in ['pai','vcd']:
        a=c=0;bn=dn=0
        for d in ['visualpuzzles','mathvision']:
            L=load(d)
            for i in F:
                if i not in L[m]: continue
                if f(i): a+=L[m][i]['correct']; bn+=1
                else: c+=L[m][i]['correct']; dn+=1
        print(f'   {name:48s} {m}: fixed {a}/{bn} ({a/bn:.0%}) with vs {c}/{dn} ({c/dn:.0%}) without, Fisher p={fisher(a,bn-a,c,dn-c):.2g}')
print('== GQA by detailed question type (fixed/broken), types with n>=15')
L=load('gqa','results_gqa'); b=L['baseline']
types=collections.Counter(b[i]['meta']['types']['detailed'] for i in b)
for t,n in types.most_common():
    if n<15: continue
    ids=[i for i in b if b[i]['meta']['types']['detailed']==t]
    row=[f'{m} +{sum((not b[i]["correct"]) and L[m][i]["correct"] for i in ids)}/-{sum(b[i]["correct"] and not L[m][i]["correct"] for i in ids)}' for m in ['pai','vcd']]
    print(f'   {t:16s} n={n:3d} base={sum(b[i]["correct"] for i in ids):3d}  '+'  '.join(row))
