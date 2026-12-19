"""Answer extraction, existing benchmark scoring, and frozen GQA Codex judgments."""
from functools import lru_cache
import re

NUM = r'-?\d+(?:\.\d+)?'


def final_answer(text):
    """Return (answer string or None, how it was found)."""
    # Matches stay on one line: "the correct answer is:\n\nAnswer: A" must yield "A".
    label = r'(?im)\banswer[ \t]*(?:is)?[ \t]*[*_]*[ \t]*[:\uff1a][ \t]*[*_]*'
    hits = re.findall(label + r'[ \t]*(\S.*?)[ \t]*$', text)
    if hits:
        return hits[-1], 'answer_line'
    boxed = text.rfind('\\boxed{')
    if boxed >= 0:
        depth, start = 1, boxed + 7
        for i in range(start, len(text)):
            depth += {'{': 1, '}': -1}.get(text[i], 0)
            if depth == 0:
                return text[start:i], 'boxed'
    hits = re.findall(label + r'\s*\n\s*(\S.*?)[ \t]*$', text)   # value on the following line
    if hits:
        return hits[-1], 'next_line'
    hits = re.findall(r'(?i)\banswer\s+is\s+(.+?)(?:\.\s|\.?$|\n)', text)
    if hits:
        return hits[-1], 'answer_is'
    lines = [l for l in text.strip().splitlines() if l.strip()]
    if len(lines) == 1 and len(lines[0]) <= 40:   # bare short reply
        return lines[0], 'short_reply'
    return None, 'none'


def clean(s):
    s = re.sub(r'\\boxed\{(.*)\}', r'\1', s)
    s = re.sub(r'\\(?:text|mathrm|mathbf)\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\[()\[\]]|[$*`]', '', s)
    s = s.strip().rstrip('.').strip()
    return re.sub(r'^<(?!image)([^<>]*)>?$', r'\1', s).strip()     # template brackets copied literally


def to_number(s):
    s = re.sub(r'(?<=\d),(?=\d{3}\b)', '', s)
    s = s.replace('\u2212', '-').split('=')[-1]
    m = re.search(r'(-?)\\d?frac\{(\d+)\}\{(\d+)\}', s) or re.search(r'(-?)\b(\d+)\s*/\s*(\d+)', s)
    if m:
        return (-1 if m[1] else 1) * int(m[2]) / int(m[3]) if int(m[3]) else None
    m = re.search(NUM, s)
    return float(m[0]) if m else None


def to_choice(s, choices, options):
    valid = f'[{choices}]'
    m = (re.match(rf'\(?({valid})\)?(?=$|[\s.:,)])', s)
         or re.search(rf'(?i:option|choice)\s*\(?({valid})\b', s)
         or re.search(rf'\(({valid})\)', s))
    if m:
        return m[1]
    m = re.fullmatch(rf'\(?([{choices.lower()}])\)?', s)
    if m:
        return m[1].upper()
    norm = lambda t: re.sub(r'\s+', '', clean(t)).lower()
    same = [choices[i] for i, o in enumerate(options) if norm(o) == norm(s)]
    return same[0] if len(same) == 1 else None


def to_text(s):
    s = s.strip().lower()
    m = re.match(r'(yes|no)\b', s)
    return m[1] if m else re.sub(r'[^a-z0-9.\-]|\band\b', '', s)


def score_exact(response, item):
    """Returns dict(extracted, extract_method, correct). `extracted` is None if unparseable."""
    raw, how = final_answer(response)
    out = {'extracted': None, 'extract_method': how, 'correct': False}
    if raw is None:
        return out
    raw = clean(raw)
    if item.answer_type == 'choice':
        pred = to_choice(raw, item.choices, item.options)
        ok = pred == item.answer
    elif item.answer_type == 'number':
        pred = to_number(raw)
        ok = pred is not None and abs(pred - float(item.answer)) < 1e-6
    else:
        pred = to_text(raw)
        ok = pred == to_text(item.answer)
    out.update(extracted=pred, correct=bool(ok))
    return out


GQA_SCORING_PROTOCOL = 'codex_answer_match_v1'


@lru_cache(maxsize=1)
def _gqa_judgments():
    """Frozen assistant judgments, bound to question, reference, and exact response."""
    import json
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / 'labels/gqa_codex.json'
    data = json.loads(path.read_text())
    if data['protocol'] != GQA_SCORING_PROTOCOL:
        raise ValueError(f'Unexpected GQA scoring protocol: {data["protocol"]}')
    judgments = {}
    for q in data['questions']:
        for j in q['judgments'].values():
            key = (q['id'], q['question'], q['answer'], j['response_sha256'])
            if key in judgments and judgments[key] != j:
                raise ValueError(f'Conflicting Codex judgments: {q["id"]}')
            judgments[key] = j
    return judgments


def score(response, item):
    """GQA uses frozen Codex judgments; all other benchmarks keep existing scoring.

    Unreviewed GQA generations are pending, never guessed by a fallback matcher.
    This function replays saved judgments; it does not call Codex or any API.
    """
    if not str(getattr(item, 'id', '')).startswith('gqa_'):
        return score_exact(response, item)
    import hashlib
    key = (item.id, item.question, item.answer, hashlib.sha256(response.encode()).hexdigest())
    judgment = _gqa_judgments().get(key)
    return {'extracted': judgment['answer_read'] if judgment else final_answer(response)[0],
            'extract_method': 'codex_review' if judgment else 'pending_codex_review',
            'correct': judgment['correct'] if judgment else None,
            'scoring_protocol': GQA_SCORING_PROTOCOL,
            'scoring_status': 'reviewed' if judgment else 'pending'}
