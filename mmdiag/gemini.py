"""Gemini judges, one request at a time (the free tier has no batch API).

gemini-decision-* go through the Decisions API: they only pick a category, with probabilities.
Other gemini-* models get the same instructions and JSON schema as Claude.
"""
import base64
import json
import re
import time

from .judge import CATEGORIES, CORRECT_CRITERIA, CORRECT_INSTRUCTIONS, DECISION_INSTRUCTIONS, FACTS_CRITERIA, \
    FACTS_INSTRUCTIONS, LABELS, SCHEMA, SYSTEM, case_text


class DailyLimit(Exception):
    """The free daily quota is used up; resume tomorrow."""


def is_decision_model(model):
    return model.startswith('gemini-decision')


def make_client(model):
    from google import genai
    if is_decision_model(model):
        return genai.Client(http_options={'api_version': 'v1beta'})   # as in the Decisions API docs
    return genai.Client()


def ask_llm(client, model, row, image_b64, effort):
    from google.genai import types
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM, max_output_tokens=16000,
        response_mime_type='application/json', response_json_schema=SCHEMA,
        thinking_config=types.ThinkingConfig(thinking_level=effort))
    response = client.models.generate_content(
        model=model, config=config,
        contents=[types.Part.from_bytes(data=base64.standard_b64decode(image_b64), mime_type='image/png'),
                  case_text(row)])
    finish = response.candidates[0].finish_reason if response.candidates else None
    if getattr(finish, 'name', finish) != 'STOP':
        raise ValueError(f'finish_reason={finish}')
    verdict = json.loads(response.text)
    if verdict.get('primary') not in LABELS:
        raise ValueError(f'unknown category {verdict.get("primary")!r}')
    usage = response.usage_metadata
    return {**verdict, 'usage': {'input': usage.prompt_token_count or 0,
                                 'output': (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)}}


def ask_decision(client, model, row, image_b64, effort=None, correct=False, facts=None):
    """facts: the verified facts the model was given; the judge sees them and uses the facts-aware rules."""
    instructions, criteria = ((FACTS_INSTRUCTIONS, FACTS_CRITERIA) if facts else
                              (CORRECT_INSTRUCTIONS, CORRECT_CRITERIA) if correct else
                              (DECISION_INSTRUCTIONS, CATEGORIES))
    result = client.decisions.create(
        model=model,
        input=[{'type': 'image', 'data': image_b64, 'mime_type': 'image/png'},
               {'type': 'text', 'text': case_text(row, facts)}],
        questions={'primary': {'type': 'choice', 'instructions': instructions, 'criteria': criteria}})
    feedback = getattr(result, 'prompt_feedback', None)
    if feedback and getattr(feedback, 'block_reason', None):
        raise ValueError(f'blocked: {feedback.block_reason}')
    answer = result.answers['primary']
    p = answer.confidence
    return {'primary': answer.choice, 'probabilities': dict(answer.probabilities), 'also_present': [],
            'confidence': 'high' if p >= 0.8 else 'medium' if p >= 0.5 else 'low',
            'reference_verified': None,   # this model cannot say; --high-confidence leaves these out
            'usage': {'input': getattr(result.usage, 'total_input_tokens', 0) or 0, 'output': 0}}


def api_status(e):
    """(status code, error text) of an API error from either Gemini client, else None. The Decisions API
    raises the google.genai._interactions classes, generate_content the google.genai.errors ones."""
    from google.genai import _interactions, errors
    if isinstance(e, errors.APIError):
        return e.code, f'{e.message} {e.details}'
    if isinstance(e, _interactions.APIStatusError):
        return e.status_code, f'{e.message} {e.body}'
    if isinstance(e, (_interactions.APIConnectionError, ConnectionError)):
        return 503, str(e)
    return None


def judge_all(model, effort, rows_with_images, save, rpm, client=None, sleep=time.sleep, correct=False, facts=None):
    """Judge each (key, info, row, image) and call save(judgment) right away, so an interruption loses
    nothing. Waits when the per-minute limit is hit; stops with DailyLimit when the day's quota is gone."""
    client = client or make_client(model)
    if (correct or facts) and not is_decision_model(model):
        raise ValueError('right answers and facts runs are only judged by gemini-decision-* models')
    if correct and facts:
        raise ValueError('facts runs are judged on wrong answers only')
    ask = (lambda c, m, r, *a: ask_decision(c, m, r, *a, facts=facts[r['id']])) if facts else \
        (lambda *a: ask_decision(*a, correct=True)) if correct else ask_decision if is_decision_model(model) \
        else ask_llm
    failures, gap = {}, 60 / rpm if rpm else 0
    for key, info, row, image_b64 in rows_with_images:
        for attempt in range(6):
            started = time.monotonic()
            try:
                save({'key': key, **info, **ask(client, model, row, image_b64, effort)})
                break
            except Exception as e:
                status = api_status(e)
                if status is None:
                    if isinstance(e, (ValueError, KeyError, AttributeError, TypeError)):
                        failures[key] = f'{type(e).__name__}: {e}'   # malformed answer
                        break
                    raise
                code, text = status
                if code == 429 and re.search(r'PerDay|per day|daily', text, re.I):
                    raise DailyLimit(text[:300]) from e
                if code not in (429, 500, 502, 503, 504) or attempt == 5:
                    failures[key] = f'{code} {text[:200]}'
                    break
                wait = re.search(r'retryDelay[\'"]?:\s*[\'"]?(\d+)', text)
                sleep(int(wait.group(1)) + 1 if wait else 30 * (attempt + 1))
        sleep(max(0.0, gap - (time.monotonic() - started)))
    return failures
