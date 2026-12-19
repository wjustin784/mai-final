"""Two people check the drafted visual facts before the model sees them.

  python review_facts.py sheet                                      # writes facts_sheet.html
  python review_facts.py merge facts_review_A.json facts_review_B.json   # writes facts/facts.json

In the sheet, per question: read the image and the facts, fix any wrong fact in the text box (one fact per line),
then pick correct / has errors / gives the answer away. Export when done. merge keeps the questions that both
people marked correct (after their edits) and uses the first person's text, printing where the two texts differ.
"""
import argparse
import html
import json
import os

from mmdiag.batches import read_json, write_json
from mmdiag.data import LETTERS, load_items
from mmdiag.judge import encode_image, load_runs

ROOT = os.path.dirname(os.path.abspath(__file__))
VERDICTS = {'ok': 'Correct, and does not give the answer away',
            'wrong': 'Has a wrong or missing decisive fact that I could not fix',
            'leak': 'Gives the answer away (states the answer, the rule, or a conclusion)'}

PAGE = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Check visual facts</title><style>
body{font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:0 16px 80px;color:#1c1c1c;background:#fff}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:12px 0;display:flex;gap:12px;align-items:center;flex-wrap:wrap;z-index:1}
section{padding:28px 0;border-bottom:1px solid #ccc}section.done h2::after{content:" - checked";color:#17693a}
img{max-width:100%;max-height:520px;border:1px solid #ddd}textarea{width:100%;min-height:180px;font:inherit}
label{display:block;padding:4px 0}h2{font-size:18px}input,button{font:inherit}.note{color:#555}
</style><header><label>Your name <input id="who"></label><span id="count"></span><button id="save">Export</button></header>
<p>The model will be given these facts before the question. Check each fact against the image. Fix wrong facts in
the box (one per line). Then pick a verdict. Facts must describe only what is visible: no answer, no rule of the
pattern, no computation. Progress is kept in this browser.</p><main>__ITEMS__</main><script>
const K='mai-fact-review',R=JSON.parse(localStorage[K]||'{}'),S=[...document.querySelectorAll('section')],W=document.getElementById('who');
W.value=localStorage[K+'who']||'';W.oninput=()=>localStorage[K+'who']=W.value;
function save(){localStorage[K]=JSON.stringify(R);show()}
function show(){S.forEach(s=>s.classList.toggle('done',!!(R[s.id]&&R[s.id].verdict)));
document.getElementById('count').textContent=S.filter(s=>R[s.id]&&R[s.id].verdict).length+' / '+S.length+' checked'}
S.forEach(s=>{const t=s.querySelector('textarea'),r=R[s.id];
if(r){if(r.facts)t.value=r.facts.join('\\n');const b=s.querySelector('[value="'+r.verdict+'"]');if(b)b.checked=true}
const facts=()=>t.value.split('\\n').map(x=>x.trim()).filter(Boolean);
t.oninput=()=>{R[s.id]=Object.assign(R[s.id]||{},{facts:facts()});save()};
s.querySelectorAll('input[type=radio]').forEach(b=>b.onchange=()=>{R[s.id]=Object.assign(R[s.id]||{},{verdict:b.value,facts:facts()});save()})});show();
document.getElementById('save').onclick=()=>{const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([JSON.stringify(R,null,1)],{type:'application/json'}));
a.download='facts_review_'+(W.value.trim().replace(/\\W+/g,'_')||'unnamed')+'.json';a.click()}
</script></html>"""


def make_sheet(draft_path, results, path):
    draft = read_json(draft_path, None)
    if draft is None:
        raise SystemExit(f'{draft_path} not found; run make_facts.py --submit first')
    esc, parts = html.escape, []
    for dataset in sorted({d['dataset'] for d in draft.values()}):
        rows = load_runs(results, dataset)['baseline']
        ids = [i for i, d in draft.items() if d['dataset'] == dataset]
        images = {it.id: encode_image(it.image) for it in load_items(dataset) if it.id in ids}
        for qid in ids:
            r, d = rows[qid], draft[qid]
            options = ''.join(f'<br>({c}) {esc(o)}' for c, o in zip(LETTERS, r['options']))
            unsure = ''.join(f'<li>{esc(u)}</li>' for u in d['uncertain'])
            radios = ''.join(f'<label><input type="radio" name="{qid}" value="{v}"> {esc(t)}</label>'
                             for v, t in VERDICTS.items())
            parts.append(
                f'<section id="{esc(qid)}"><h2>{len(parts) + 1}. {esc(qid)}</h2>'
                f'<img alt="question image" src="data:image/png;base64,{images[qid]}">'
                f'<p>{esc(r["question"])}{options}</p><p>Correct answer: <b>{esc(r["answer"])}</b></p>'
                f'<p><b>Facts</b> (edit if needed, one per line)</p>'
                f'<textarea>{esc(chr(10).join(d["facts"]))}</textarea>'
                + (f'<p class="note">The writer was unsure about:</p><ul class="note">{unsure}</ul>' if unsure else '')
                + (f'<p class="note">The writer thinks these facts are not enough to solve it.</p>'
                   if not d['sufficient'] else '') + radios + '</section>')
    with open(path, 'w') as f:
        f.write(PAGE.replace('__ITEMS__', ''.join(parts)))
    print(f'{path}: {len(parts)} questions, {os.path.getsize(path) / 1e6:.0f} MB')


def merge(first, second, draft_path, out):
    a, b, draft = read_json(first, {}), read_json(second, {}), read_json(draft_path, {})
    text = lambda r, q: r.get(q, {}).get('facts') or draft[q]['facts']  # noqa: E731
    kept, counts = {}, {}
    for q in draft:
        va, vb = a.get(q, {}).get('verdict'), b.get(q, {}).get('verdict')
        counts[(va, vb)] = counts.get((va, vb), 0) + 1
        if va == vb == 'ok':
            kept[q] = text(a, q)
            if text(a, q) != text(b, q):
                print(f'{q}: the two edited texts differ; using {os.path.basename(first)}')
    write_json(out, kept)
    print(f'{len(kept)} of {len(draft)} questions kept in {out}')
    for (va, vb), n in sorted(counts.items(), key=str):
        print(f'  {va} / {vb}: {n}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sheet')
    s.add_argument('--draft', default=os.path.join(ROOT, 'facts', 'draft.json'))
    s.add_argument('--results', default=os.path.join(ROOT, 'results'))
    s.add_argument('--out', default='facts_sheet.html')
    m = sub.add_parser('merge')
    m.add_argument('first')
    m.add_argument('second')
    m.add_argument('--draft', default=os.path.join(ROOT, 'facts', 'draft.json'))
    m.add_argument('--out', default=os.path.join(ROOT, 'facts', 'facts.json'))
    args = ap.parse_args()
    if args.cmd == 'sheet':
        make_sheet(args.draft, args.results, args.out)
    else:
        merge(args.first, args.second, args.draft, args.out)


if __name__ == '__main__':
    main()
