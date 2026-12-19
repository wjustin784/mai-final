"""Check the judge against people.

  python label_errors.py sheet --n 50                          # writes label_sheet.html
  python label_errors.py agree labels_amy.json labels_bob.json # two people
  python label_errors.py agree labels_amy.json errors/gemini-4-hydrogen   # a person and a judge

Open the sheet in a browser, label, press Export. The first 50 of a 100-answer sheet are the 50-answer
sheet, and labels carry over in the same browser, so a sheet can be enlarged later. Everybody gets the same answers to label, and the
sheet shows neither the method nor the judge's opinion.
"""
import argparse
import html
import json
import os
from collections import Counter

from mmdiag.config import stable_seed
from mmdiag.data import DATASETS, load_items
from mmdiag.judge import CATEGORIES, LABELS, encode_image, errors_to_judge, load_judgments

ROOT = os.path.dirname(os.path.abspath(__file__))

PAGE = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Error labelling</title><style>
body{font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:0 16px 80px;color:#1c1c1c;background:#fff}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:12px 0;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
section{padding:28px 0;border-bottom:1px solid #ccc}section.done h2::after{content:" - labelled";color:#17693a}
img{max-width:100%;max-height:480px;border:1px solid #ddd}pre{white-space:pre-wrap;font:inherit;background:#f5f5f3;padding:12px}
label{display:block;padding:4px 0}h2{font-size:18px}input,button{font:inherit}
</style><header><label>Your name <input id="who"></label><span id="count"></span><button id="save">Export labels</button></header>
<p>Each answer below is wrong. Find the <b>earliest mistake that leads to the wrong answer</b> and pick its
category. Progress is kept in this browser.</p><main>__ITEMS__</main><script>
const K='__KEY__',L=JSON.parse(localStorage[K]||'{}'),S=[...document.querySelectorAll('section')],W=document.getElementById('who');
W.value=localStorage[K+'who']||'';W.oninput=()=>localStorage[K+'who']=W.value;
function show(){S.forEach(s=>s.classList.toggle('done',s.id in L));document.getElementById('count').textContent=Object.keys(L).length+' / '+S.length+' labelled'}
S.forEach(s=>{if(L[s.id]){const r=s.querySelector('[value="'+L[s.id]+'"]');if(r)r.checked=true}
s.onchange=e=>{L[s.id]=e.target.value;localStorage[K]=JSON.stringify(L);show()}});show();
document.getElementById('save').onclick=()=>{const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([JSON.stringify(L,null,1)],{type:'application/json'}));
a.download='labels_'+(W.value.trim().replace(/\\W+/g,'_')||'unnamed')+'.json';a.click()}
</script></html>"""


def pick(results, n, seed=42):
    """n errors, split evenly over the datasets, at most one per question."""
    chosen = []
    available = {d: errors_to_judge(results, d) for d in DATASETS}
    available = {d: errors for d, errors in available.items() if errors}
    for k, (dataset, errors) in enumerate(available.items()):
        share, seen = n // len(available) + (k < n % len(available)), set()
        for key in sorted(errors, key=lambda key: stable_seed(seed, key)):
            if len(seen) < share and errors[key]['id'] not in seen:
                seen.add(errors[key]['id'])
                chosen.append((key, errors[key]))
    return chosen


def make_sheet(results, n, path):
    chosen = pick(results, n)
    images = {}
    for dataset in DATASETS:
        ids = {r['id'] for _, r in chosen if r['dataset'] == dataset}
        if not ids:
            continue
        images.update({i.id: encode_image(i.image) for i in load_items(dataset) if i.id in ids})
    esc, parts = html.escape, []
    for num, (key, r) in enumerate(chosen, 1):
        options = ''.join(f'<br>({c}) {esc(o)}' for c, o in zip('ABCDEFGHIJ', r['options']))
        radios = ''.join(f'<label><input type="radio" name="{key}" value="{c}"> <b>{c}</b>: {esc(t)}</label>'
                         for c, t in CATEGORIES.items())
        parts.append(f'<section id="{key}"><h2>{num}. {esc(r["id"])}</h2>'
                     f'<img alt="question image" src="data:image/png;base64,{images[r["id"]]}">'
                     f'<p>{esc(r["question"])}{options}</p><p>Correct answer: <b>{esc(r["answer"])}</b>. '
                     f'The model answered: <b>{esc(str(r["extracted"]))}</b></p>'
                     f'<pre>{esc(r["response"])}</pre>{radios}</section>')
    with open(path, 'w') as f:
        f.write(PAGE.replace('__KEY__', 'mai-error-labels').replace('__ITEMS__', ''.join(parts)))
    print(f'{path}: {len(chosen)} answers, {os.path.getsize(path) / 1e6:.0f} MB')


def load_labels(path):
    if os.path.isdir(path):
        return {k: j['primary'] for k, j in load_judgments(path).items()}
    with open(path) as f:
        return json.load(f)


def kappa(a, b):
    """(observed agreement, Cohen's kappa) of two equally long label lists."""
    n = len(a)
    seen = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    chance = sum(ca[c] * cb[c] for c in ca) / n ** 2
    return seen, (seen - chance) / (1 - chance) if chance < 1 else float('nan')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sheet')
    s.add_argument('--n', type=int, default=50)
    s.add_argument('--results', default=os.path.join(ROOT, 'results'))
    s.add_argument('--out', default='label_sheet.html')
    g = sub.add_parser('agree')
    g.add_argument('first')
    g.add_argument('second')
    args = ap.parse_args()

    if args.cmd == 'sheet':
        return make_sheet(args.results, args.n, args.out)
    a, b = load_labels(args.first), load_labels(args.second)
    shared = sorted(a.keys() & b.keys())
    if not shared:
        ap.error('the two sets have no answer in common')
    x, y = [a[k] for k in shared], [b[k] for k in shared]
    seen, k = kappa(x, y)
    print(f"{len(shared)} answers labelled by both: agreement {seen:.0%}, Cohen's kappa {k:.2f}\n")
    pairs = Counter(zip(x, y))
    print('| rows: first, columns: second | ' + ' | '.join(LABELS) + ' |\n' + '|---' * (len(LABELS) + 1) + '|')
    for r in LABELS:
        print(f'| {r} | ' + ' | '.join(str(pairs[r, c]) for c in LABELS) + ' |')


if __name__ == '__main__':
    main()
