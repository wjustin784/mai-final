from load import *
import re
from math import comb
def sign_p(a,b):
    n=a+b; k=min(a,b); return min(1,2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1
CJK=re.compile(r'[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]')
LOOK=re.compile(r'(visually inspect|looking at the (image|figure|diagram|picture)|from the (image|figure|diagram|picture)|in the (image|figure|diagram|picture)|observ(e|ing) the (image|figure)|upon (close )?(inspection|observation)|we can see|i can see|appears? to)',re.I)
def run(res,dsets,label):
    print('==',label)
    for m in M:
        n=cjk=0; look=[]
        for d in dsets:
            L=load(d,res)
            for x in L[m].values():
                n+=1; cjk+=bool(CJK.search(x['response'])); look.append(len(LOOK.findall(x['response'])))
        print(f'   {m:8s} responses {n}: with CJK/foreign script {cjk}; image-reference phrases per response {sum(look)/n:.2f}')
run('results',D,'original benchmarks (no facts)')
run('results_facts_all',['visualpuzzles','mathvision'],'facts run')
# paired look phrases on facts run
for m in ['pai','vcd','vti']:
    hi=lo=0
    for d in ['visualpuzzles','mathvision']:
        L=load(d,'results_facts_all')
        for i in L[m]:
            a=len(LOOK.findall(L['baseline'][i]['response'])); c=len(LOOK.findall(L[m][i]['response'])); hi+=c>a; lo+=c<a
    print(f'facts run {m}: more image-reference phrases than baseline {hi}, fewer {lo}, p={sign_p(hi,lo):.2g}')
