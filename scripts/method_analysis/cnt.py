from load import *
import statistics as st
L=load('doyouseeme'); b=L['baseline']
def num(v):
    try: return float(v)
    except: return None
ids=[i for i in b if num(b[i]['answer']) is not None and b[i]['answer_type']=='number']
print('numeric q',len(ids))
for m in M:
    e=[num(L[m][i]['extracted'])-num(b[i]['answer']) for i in ids if num(L[m][i]['extracted']) is not None]
    over=sum(x>0 for x in e); under=sum(x<0 for x in e)
    print(f'{m:8s} n={len(e)} over={over} under={under} exact={sum(x==0 for x in e)} mean={st.mean(e):+.2f} median={st.median(e):+.1f}')
# paired: on questions both answered, method error minus baseline error direction
print('-- broken by method (baseline right, method wrong): over vs under')
for m in ['pai','vcd','vti']:
    o=u=0
    for i in ids:
        bv,mv,g=num(b[i]['extracted']),num(L[m][i]['extracted']),num(b[i]['answer'])
        if bv==g and mv is not None and mv!=g: o+=mv>g; u+=mv<g
    fo=fu=0
    for i in ids:
        bv,mv,g=num(b[i]['extracted']),num(L[m][i]['extracted']),num(b[i]['answer'])
        if mv==g and bv is not None and bv!=g: fo+=bv>g; fu+=bv<g
    print(f'{m}: broken over={o} under={u} | fixed (baseline was) over={fo} under={fu}')
# by category
print('-- by category, mean signed error baseline/pai/vcd')
for c in sorted(set(b[i]['meta']['category'] for i in ids)):
    cid=[i for i in ids if b[i]['meta']['category']==c]
    row=[]
    for m in M:
        e=[num(L[m][i]['extracted'])-num(b[i]['answer']) for i in cid if num(L[m][i]['extracted']) is not None]
        row.append(f'{m}:{st.mean(e):+.2f}(o{sum(x>0 for x in e)}/u{sum(x<0 for x in e)})' if e else m+':-')
    print(c,len(cid),' '.join(row))
