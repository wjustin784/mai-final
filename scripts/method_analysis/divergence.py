"""How much each method changes the output: identical responses, words before the first difference, answers changed."""
from load import *
import statistics as st
def firstdiff(a,b):
    for k in range(min(len(a),len(b))):
        if a[k]!=b[k]: return k
    return min(len(a),len(b))
for d in D:
    L=load(d); b=L['baseline']
    for m in ['pai','vcd','vti']:
        fd=[len(b[i]['response'][:firstdiff(b[i]['response'],L[m][i]['response'])].split()) for i in b]
        print(d,m,'identical',sum(L[m][i]['response']==b[i]['response'] for i in b),
              'median words before first difference',st.median(fd),
              'answer changed',sum(str(L[m][i]['extracted'])!=str(b[i]['extracted']) for i in b),
              'median length base/method',st.median(x['n_tokens'] for x in b.values()),st.median(x['n_tokens'] for x in L[m].values()))
