from load import *
import re,statistics as st
from math import comb
def sign_p(a,b):
    n=a+b; k=min(a,b); return min(1,2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1
F=json.load(open(R+'/facts/facts_all.json'))
STOP=set('''the a an of in to is are there how many what which and or with that this it its be as at by for from on each one two three four five six seven eight nine ten other has have shows show figure image left right top bottom side front back same than into its they them their these those both all any some not no only also very can there's labelled labeled'''.split())
def words(s): return re.findall(r"[a-z]+|\d+(?:\.\d+)?",s.lower())
def content(s): return set(w for w in words(s) if w not in STOP and len(w)>2 or w.isdigit())
def nums(s): return set(re.findall(r"\d+(?:\.\d+)?",s))
rows=[]
for d in ['visualpuzzles','mathvision']:
    L=load(d,'results_facts_all'); b=L['baseline']
    for i in b:
        if i not in F: continue
        ftxt=' '.join(F[i]); q=b[i]['question']
        fc=content(ftxt)-content(q)   # fact words not already in question
        fn=nums(ftxt)-nums(q)-nums(' '.join(map(str,b[i].get('options') or [])))
        for m in M:
            r=L[m][i]['response']; rw=set(words(r))
            rows.append(dict(id=i,m=m,fc=len(fc&rw)/len(fc) if fc else None, fn=len(fn&rw)/len(fn) if fn else None,
                             qc=len(content(q)&rw)/max(1,len(content(q))),correct=L[m][i]['correct']))
import collections
by=collections.defaultdict(dict)
for r in rows: by[r['id']][r['m']]=r
for key,lab in [('fc','fact content words (not in question)'),('fn','fact numbers (not in question/options)'),('qc','question content words (style control)')]:
    print('==',lab)
    for m in M:
        v=[by[i][m][key] for i in by if by[i][m][key] is not None]; print(f'   {m:8s} mean {st.mean(v):.2f} n={len(v)}')
    for m in ['pai','vcd','vti']:
        hi=lo=0
        for i in by:
            a,c=by[i]['baseline'][key],by[i][m][key]
            if a is None: continue
            hi+=c>a; lo+=c<a
        print(f'   {m} vs baseline: higher {hi} lower {lo} p={sign_p(hi,lo):.2g}')
