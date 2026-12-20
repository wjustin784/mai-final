"""What the judge model is asked, and how wrong answers are identified. No network access here."""
import base64
import hashlib
import io
import json
import os
from glob import glob

from PIL import Image

# The five categories on the proposal slides, restated so they can be decided from a written answer.
CATEGORIES = {
    'perception': 'The first mistake is a visual fact (object, count, colour, position, symbol, relation) '
                  'that is wrong the first time it is stated, or a decisive visual fact that was never noticed.',
    'memory_access': 'A fact was stated correctly at first, but a later step misquotes, contradicts or drops '
                     'that same fact.',
    'evidence_utilization': 'The correct decisive facts are stated and stay correct, but the answer does not '
                            'use them: it is a guess, rests on prior knowledge or irrelevant facts, or '
                            'contradicts what the response itself just established.',
    'integration': 'The individual facts are correct and are used, but two or more facts or constraints are '
                   'not combined correctly, e.g. one constraint is satisfied while another is forgotten.',
    'reasoning': 'The relevant facts are correct, but a deduction is invalid: wrong rule, wrong formula, '
                 'arithmetic error, or a non sequitur.',
    'other': 'None of the above applies: the response is actually right, the reference answer or question is '
             'faulty, or the response has no content to judge.',
}
LABELS = list(CATEGORIES)

SYSTEM = f"""You diagnose why a vision-language model got a visual question wrong. You see the image, the \
question, the reference answer, and the model's full response. The response was marked wrong.

First work out from the image yourself why the reference answer is correct. Then read the response from the \
start, check each visual claim against the image, and find the earliest mistake that leads to the wrong answer. \
Later mistakes that only follow from it do not change the primary category.

Categories:
{chr(10).join(f'- {name}: {text}' for name, text in CATEGORIES.items())}

Fields to return:
- why_reference_is_correct: one or two sentences.
- reference_verified: true only if you could confirm the reference answer from the image yourself. If you \
could not, say false; do not invent a justification.
- first_mistake_quote: the exact words of the response containing the earliest decisive mistake, or an empty \
string if the mistake is an omission.
- explanation: one or two sentences on what is wrong there.
- primary: the category of that earliest decisive mistake.
- also_present: other categories with their own independent mistake in the response; usually empty.
- confidence: high, medium or low. Use low when two categories fit about equally well.

Judge only what is written. A vague response with no checkable visual fact is perception if the decisive \
visual fact is missing from it."""

_STR = {'type': 'string'}
SCHEMA = {
    'type': 'object',
    'properties': {
        'why_reference_is_correct': _STR,
        'reference_verified': {'type': 'boolean'},
        'first_mistake_quote': _STR,
        'explanation': _STR,
        'primary': {'type': 'string', 'enum': LABELS},
        'also_present': {'type': 'array', 'items': {'type': 'string', 'enum': LABELS}},
        'confidence': {'type': 'string', 'enum': ['high', 'medium', 'low']},
    },
    'additionalProperties': False,
}
SCHEMA['required'] = list(SCHEMA['properties'])


# For classifiers that only pick one option (Gemini Decision): the same rules, without the written fields.
DECISION_INSTRUCTIONS = """The input shows a vision-language model's response to a visual question; the response \
was marked wrong. Work out from the image why the reference answer is correct, read the response from the start, \
check each visual claim against the image, and find the earliest mistake that leads to the wrong answer. Later \
mistakes that only follow from it do not count. Which category is that earliest decisive mistake? A vague \
response with no checkable visual fact is perception if the decisive visual fact is missing from it."""


# ---- Right answers: reached by sound steps, or right despite a mistake? (Gemini Decision only) ----

CORRECT_CRITERIA = {
    'sound': 'Every decisive visual fact in the response is correct and every step that leads to the answer is '
             'valid; the answer follows from what is written.',
    **{name: f'The final answer is right, but the response has a decisive mistake of this kind on the way: '
             f'{text[0].lower() + text[1:]}'
       for name, text in CATEGORIES.items() if name != 'other'},
    'other': 'None of the above applies: the reference answer or question is faulty, or the response has no '
             'reasoning to check (it only states an answer).',
}
CORRECT_INSTRUCTIONS = """The input shows a vision-language model's response to a visual question; the final \
answer matches the reference answer. Work out from the image why the reference answer is correct, read the \
response from the start, and check each visual claim against the image and each step. Was the answer reached \
soundly, or is it right by luck, by a guess, or despite a mistake? If there is a mistake, which category is the \
earliest decisive one? Small slips that do not affect the answer do not count."""

# ---- Wrong answers to questions that came with verified visual facts (run.py --facts) ----

FACTS_CRITERIA = {
    **CATEGORIES,
    'perception': 'The first mistake is a visual fact (object, count, colour, position, symbol, relation) that is '
                  'wrong the first time it is stated, or a decisive visual fact that was never noticed, AND the '
                  'verified facts given with the question do not settle that fact.',
    'evidence_utilization': 'The response does not use the evidence it has: it states a visual fact that '
                            'contradicts the verified facts given with the question, ignores a given fact that '
                            'decides the answer, guesses, rests on prior knowledge or irrelevant facts, or '
                            'contradicts what the response itself just established.',
}
FACTS_INSTRUCTIONS = """The input shows a vision-language model's response to a visual question; the response \
was marked wrong. Before the question, the model was given the verified visual facts shown in <verified_facts>; \
they were checked by people and are correct. Work out from the image why the reference answer is correct, read \
the response from the start, check each claim against the verified facts and the image, and find the earliest \
mistake that leads to the wrong answer. Later mistakes that only follow from it do not count. Which category is \
that earliest decisive mistake? A wrong visual claim that a verified fact had already settled is \
evidence_utilization, not perception: the model was told the fact and did not use it."""


def prompt_version(correct=False, facts=False):
    if facts:
        return hashlib.sha256((FACTS_INSTRUCTIONS + json.dumps(FACTS_CRITERIA)).encode()).hexdigest()[:12]
    if correct:
        return hashlib.sha256((CORRECT_INSTRUCTIONS + json.dumps(CORRECT_CRITERIA)).encode()).hexdigest()[:12]
    return hashlib.sha256((SYSTEM + json.dumps(SCHEMA) + DECISION_INSTRUCTIONS).encode()).hexdigest()[:12]


def error_key(row):
    """Same question + same response = same key, so methods that answer identically share one judgment."""
    text = '\x1f'.join([row['dataset'], row['id'], row['response']])
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def load_runs(results, dataset):
    """{tag: {id: row}} with the baseline first."""
    runs = {}
    for path in sorted(glob(os.path.join(results, dataset, '*.jsonl'))):
        with open(path) as f:
            rows = {r['id']: r for r in map(json.loads, f)}
        if rows:
            runs[os.path.basename(path)[:-6]] = rows
    return dict(sorted(runs.items(), key=lambda kv: kv[0] != 'baseline'))


def errors_to_judge(results, dataset, limit=None):
    """{key: row} for wrong, finished answers to the first `limit` questions. Cut-off answers are skipped:
    they are reported as their own class."""
    todo = {}
    for rows in load_runs(results, dataset).values():
        for row in list(rows.values())[:limit]:
            if row['correct'] is False and not row['truncated']:
                todo.setdefault(error_key(row), row)
    return todo


def correct_to_judge(results, dataset, limit=None):
    """{key: row} for right, finished answers; the counterpart of errors_to_judge."""
    todo = {}
    for rows in load_runs(results, dataset).values():
        for row in list(rows.values())[:limit]:
            if row['correct'] and not row['truncated']:
                todo.setdefault(error_key(row), row)
    return todo


def load_judgments(folder):
    path = os.path.join(folder, 'judgments.jsonl')
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {j['key']: j for j in map(json.loads, f)}


def encode_image(image, min_pixels=400_000):
    """PNG as base64. Small pictures are enlarged so fine detail is readable."""
    scale = (min_pixels / (image.width * image.height)) ** 0.5
    if scale > 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, 'PNG')
    return base64.standard_b64encode(buf.getvalue()).decode()


def case_text(row, facts=None):
    """The question, reference answer and response as the judge sees them. The method is never named, so
    the judge is blind to it. facts: the verified facts the model was given with the question, if any."""
    question = row['question']
    if row['options']:
        question += '\n' + '\n'.join(f'({c}) {o}' for c, o in zip('ABCDEFGHIJ', row['options']))
    given = ('<verified_facts>\n' + '\n'.join(f'- {f}' for f in facts) + '\n</verified_facts>\n\n'
             if facts else '')
    return (given + f"<question>\n{question}\n</question>\n\n<reference_answer>{row['answer']}</reference_answer>\n\n"
            f"<answer_extracted_from_response>{row['extracted']}</answer_extracted_from_response>\n\n"
            f"<response>\n{row['response']}\n</response>")


def build_params(row, image_b64, model, effort):
    """Claude request body."""
    return {
        'model': model,
        'max_tokens': 16000,
        'system': SYSTEM,
        'output_config': {'effort': effort, 'format': {'type': 'json_schema', 'schema': SCHEMA}},
        'messages': [{'role': 'user', 'content': [
            {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': image_b64}},
            {'type': 'text', 'text': case_text(row)}]}],
    }


# ---- Flips: the same question, one run right and the other wrong. What did the wrong one get wrong? ----

VISUAL_KINDS = {
    'counting': 'how many objects, sides, dots, cells, lines ...',
    'position_direction': 'where something is, which way it points or turns, left/right/up/down, inside/outside, '
                          'order, spatial relations between objects',
    'shape_pattern': 'which shape or pattern something is, whether two figures are the same, what changes '
                     'between panels',
    'text_number': 'reading digits, letters, labels, symbols, tick marks or values written in the image',
    'color': 'which colour or shading something has',
    'measurement': 'judging length, angle, size, area or proportion by eye',
    'missed_element': 'a decisive object, line or label was never noticed at all',
    'correspondence': 'which element matches, connects to or maps to which (across panels, in a net, along a path)',
    'other_visual': 'a visual mistake that fits none of the above',
    'not_visual': 'the earliest decisive mistake is not a perception mistake',
}
FLIP_SYSTEM = f"""You compare two responses of a vision-language model to the same visual question. You see the \
image, the question, the reference answer and both full responses. One response reached the reference answer and \
the other did not; you are told which. They come from slightly different versions of the same model.

First work out from the image yourself why the reference answer is correct. Then read the wrong response from the \
start, check each visual claim against the image, and find its earliest decisive mistake. Compare it with what the \
right response says about the same thing.

Categories of the earliest decisive mistake:
{chr(10).join(f'- {name}: {text}' for name, text in CATEGORIES.items())}

If the category is perception, say what kind of visual thing was misread:
{chr(10).join(f'- {name}: {text}' for name, text in VISUAL_KINDS.items() if name != 'not_visual')}
Otherwise visual_kind is not_visual.

Fields to return:
- why_reference_is_correct: one or two sentences.
- reference_verified: true only if you could confirm the reference answer from the image yourself.
- wrong_quote: the exact words of the wrong response containing its earliest decisive mistake, or an empty \
string if the mistake is an omission.
- right_quote: the exact words of the right response about the same thing, or an empty string if it does not \
address it.
- difference: one or two sentences on what the two responses see or do differently at that point.
- primary: category of the wrong response's earliest decisive mistake.
- visual_kind: as above.
- right_is_sound: true if the right response reaches the reference answer with correct visual facts and valid \
steps; false if it is right by luck, a guess, or despite its own mistakes.
- confidence: high, medium or low.

Judge only what is written."""

FLIP_SCHEMA = {
    'type': 'object',
    'properties': {
        'why_reference_is_correct': _STR,
        'reference_verified': {'type': 'boolean'},
        'wrong_quote': _STR,
        'right_quote': _STR,
        'difference': _STR,
        'primary': {'type': 'string', 'enum': LABELS},
        'visual_kind': {'type': 'string', 'enum': list(VISUAL_KINDS)},
        'right_is_sound': {'type': 'boolean'},
        'confidence': {'type': 'string', 'enum': ['high', 'medium', 'low']},
    },
    'additionalProperties': False,
}
FLIP_SCHEMA['required'] = list(FLIP_SCHEMA['properties'])


def flip_prompt_version():
    return hashlib.sha256((FLIP_SYSTEM + json.dumps(FLIP_SCHEMA)).encode()).hexdigest()[:12]


def flips_to_judge(results, dataset):
    """{key: flip} for every method x question where exactly one of baseline and method is right. Questions
    where the wrong side was cut off are skipped: there is no finished answer to compare."""
    runs = load_runs(results, dataset)
    base, todo = runs.get('baseline', {}), {}
    for method, rows in runs.items():
        if method == 'baseline':
            continue
        for qid, b in base.items():
            m = rows.get(qid)
            if m is None or b['correct'] is None or m['correct'] is None or b['correct'] == m['correct']:
                continue
            right, wrong = (m, b) if m['correct'] else (b, m)
            if wrong['truncated']:
                continue
            key = hashlib.sha256('\x1f'.join([dataset, qid, method]).encode()).hexdigest()[:32]
            todo[key] = {'dataset': dataset, 'id': qid, 'method': method,
                         'direction': 'fixed' if m['correct'] else 'broken', 'right': right, 'wrong': wrong}
    return todo


def flip_text(key, flip):
    """Both responses in an order fixed by the key's hash, so neither position nor label tells which run
    (or which method) wrote them."""
    right, wrong = flip['right'], flip['wrong']
    first_is_right = int(key[0], 16) % 2 == 0
    pair = [(right, 'reached the reference answer'), (wrong, 'did NOT reach the reference answer')]
    if not first_is_right:
        pair.reverse()
    question = right['question']
    if right['options']:
        question += '\n' + '\n'.join(f'({c}) {o}' for c, o in zip('ABCDEFGHIJ', right['options']))
    parts = [f"<question>\n{question}\n</question>\n\n<reference_answer>{right['answer']}</reference_answer>"]
    for n, (row, verdict) in enumerate(pair, 1):
        parts.append(f'<response_{n} answer="{row["extracted"]}" verdict="{verdict}">\n{row["response"]}\n'
                     f'</response_{n}>')
    return '\n\n'.join(parts)


def build_flip_params(key, flip, image_b64, model, effort):
    return {
        'model': model,
        'max_tokens': 16000,
        'system': FLIP_SYSTEM,
        'output_config': {'effort': effort, 'format': {'type': 'json_schema', 'schema': FLIP_SCHEMA}},
        'messages': [{'role': 'user', 'content': [
            {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': image_b64}},
            {'type': 'text', 'text': flip_text(key, flip)}]}],
    }
