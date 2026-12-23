from load import *
from math import comb
def sign_p(a,b):
    n=a+b; k=min(a,b); return min(1,2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1
J=flips()
G={'where/how many':{'position_direction','counting'},'what it looks like':{'shape_pattern','measurement','color','correspondence'},'missed element':{'missed_element'},'not visual (reasoning)':{'not_visual'}}
for m in ['pai','vcd']:
    print('=====',m)
    for g,ks in G.items():
        for sound in [False,True]:
            row=[]
            tf=tb=0
            for d in D+['ALL']:
                sel=[j for j in J if j['method']==m and j['visual_kind'] in ks and (d=='ALL' or j['dataset']==d) and (not sound or j['right_is_sound'])]
                f=sum(j['direction']=='fixed' for j in sel); b=sum(j['direction']=='broken' for j in sel)
                row.append(f'{d[:6]} {f}/{b}' + (f' p={sign_p(f,b):.2g}' if d=='ALL' else ''))
            print(f'  {g:24s} {"sound" if sound else "all  "}: '+' | '.join(row))
