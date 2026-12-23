from load import *
import re
J=flips()
FEAT={
 'occluded/partly hidden':r'occlu|partly hidden|partially hidden|hidden behind|behind (another|the)|obscur',
 'small/thin/fine detail':r'\bsmall\b|\btiny\b|\bthin\b|fine detail|subtle|faint|light (grey|gray|line)',
 'edge/corner/periphery':r'\bedge\b|\bcorner\b|periphery|border|margin|outer',
 'line/segment/arrow':r'\bline\b|\blines\b|segment|arrow|stroke|diagonal',
 'number/label/text':r'\blabel|\bnumber\b|digit|letter|written|text\b|reads? ',
 'colour':r'colou?r|shade|shaded|black|white|red|blue|green|yellow|grey|gray',
 'count of items':r'\bcount|\bnumber of|how many|extra|additional|one more|one fewer|missing one',
 'left/right/up/down':r'\bleft\b|\bright\b|above|below|\btop\b|\bbottom\b|orientation|rotat|mirror|flip',
}
def tally(sel):
    c=collections.Counter(); n=0
    for j in sel:
        t=(j['difference']+' '+j.get('wrong_quote','')).lower(); n+=1
        for k,p in FEAT.items():
            if re.search(p,t): c[k]+=1
    return n,c
for m in ['pai','vcd']:
    print('=====',m)
    for kind in ['ALL perception', 'missed_element']:
        for dirn in ['fixed','broken']:
            sel=[j for j in J if j['method']==m and j['direction']==dirn and j['primary']=='perception' and (kind=='ALL perception' or j['visual_kind']==kind)]
            n,c=tally(sel)
            print(f'  {kind:15s} {dirn:6s} n={n:3d} '+'  '.join(f'{k.split("/")[0]}:{c[k]}' for k in FEAT))
    print('  visual_kind counts fixed/broken:', {k:(sum(1 for j in J if j['method']==m and j['direction']=='fixed' and j['visual_kind']==k), sum(1 for j in J if j['method']==m and j['direction']=='broken' and j['visual_kind']==k)) for k in sorted(set(j['visual_kind'] for j in J))})
