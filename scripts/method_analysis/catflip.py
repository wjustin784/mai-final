from load import *
from math import comb
def sign_p(a,b):
    n=a+b; k=min(a,b); return min(1,2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1
for d in D:
    L=load(d); b=L['baseline']
    print('=====',d)
    cats=collections.Counter(x['meta']['category'] for x in b.values())
    for c,n in sorted(cats.items(),key=lambda x:-x[1]):
        ids=[i for i in b if b[i]['meta']['category']==c]
        row=[]
        for m in ['pai','vcd']:
            f=sum((not b[i]['correct']) and L[m][i]['correct'] for i in ids); k=sum(b[i]['correct'] and not L[m][i]['correct'] for i in ids)
            row.append(f'{m} +{f}/-{k}'+('*' if sign_p(f,k)<0.05 else ' '))
        print(f'  {c[:34]:34s} n={n:3d} base={sum(b[i]["correct"] for i in ids):3d}  '+'  '.join(row))
