import json,collections,os
R=os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
M=['baseline','pai','vcd','vti']; D=['visualpuzzles','doyouseeme','mathvision']
def load(d,res='results'):
    return {m:{(x:=json.loads(l))['id']:x for l in open(f'{R}/{res}/{d}/{m}.jsonl')} for m in M if os.path.exists(f'{R}/{res}/{d}/{m}.jsonl')}
def flips():
    return [json.loads(l) for l in open(f'{R}/errors/flips-claude-opus-5-5/judgments.jsonl')]
