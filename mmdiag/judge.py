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


def prompt_version():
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
            if not row['correct'] and not row['truncated']:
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


def case_text(row):
    """The question, reference answer and response as the judge sees them. The method is never named, so
    the judge is blind to it."""
    question = row['question']
    if row['options']:
        question += '\n' + '\n'.join(f'({c}) {o}' for c, o in zip('ABCDEFGHIJ', row['options']))
    return (f"<question>\n{question}\n</question>\n\n<reference_answer>{row['answer']}</reference_answer>\n\n"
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
