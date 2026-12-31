#!/usr/bin/env python3
"""GSM8K: 0.9 exact numeric correctness + 0.1 standalone raw final-line format.

Accuracy accepts an explicit final numeric answer without requiring ####:
boxed numbers, answer labels, answer tags, and a bare final numeric line.
HY4 uses require_thought_end=True because its prompt opens <think:opensource>.
Only the answer after a completed thought is scored in that mode. An inline
terminal #### number earns accuracy, but the raw final line must independently
match #### number to earn format. No ground-truth-directed answer extraction.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

REWARD_VERSION = 'gsm8k-accuracy90-format10-v3'
_DECIMAL = r'[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)'
_NUMBER = _DECIMAL + r'(?:[eE][-+]?\d{1,3})?'
_STRICT = re.compile(r'####\s*(' + _DECIMAL + r')')
_LABEL = re.compile(
    r'^(?:(?:therefore|thus|so)[,:]?\s*)?'
    r'(?:(?:the\s+)?(?:final\s+)?answer(?:\s+is)?\s*[:=]?\s*'
    r'|(?:最终)?答案(?:是|为)?\s*[:：=]?\s*|#{1,6}\s*)', re.IGNORECASE)
_BOX = re.compile(r'\\boxed\{\s*(' + _NUMBER + r')\s*\}\s*[$\s,.!。]*$')
_PAYLOAD = re.compile(
    r'\$?\s*(' + _NUMBER + r')'
    r'((?:\s*%|\s+[A-Za-z]+(?:[ -][A-Za-z]+){0,2}))?\s*[,.!。]?')
_NON_UNITS = frozenset('or and but because maybe possibly approximately not no wrong incorrect unsure uncertain if'.split())
_THOUGHT_TAG = re.compile(r'<(?P<close>/?)think(?::[a-z0-9_.-]+)?\s*>', re.IGNORECASE)
_FINAL_MARKER = re.compile(r'(?<!#)####(?!#)')


def _norm(value: str) -> Decimal | None:
    text = str(value).strip()
    if re.fullmatch(_NUMBER, text) is None:
        return None
    try:
        result = Decimal(text.replace(',', ''))
        return result if result.is_finite() else None
    except (InvalidOperation, ValueError):
        return None


def _answer_surface(text: str, require_thought_end: bool = False) -> str:
    # The opening tag may be in the prompt, outside solution_str. Track explicit
    # nesting while also accepting a closing tag for that implicit opening.
    depth = 0
    boundary = 0
    closed = False
    for tag in _THOUGHT_TAG.finditer(text):
        if tag.group('close'):
            depth = max(0, depth - 1)
            if depth == 0:
                boundary = tag.end()
                closed = True
        else:
            depth += 1
    if depth or (require_thought_end and not closed):
        return ''
    return text[boundary:].strip()


def extract_answer(solution: str, require_thought_end: bool = False) -> Decimal | None:
    text = _answer_surface(solution, require_thought_end)
    if not text:
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # A fenced final number is an answer, but it does not satisfy #### format.
    if len(lines) >= 3 and lines[-1] == '```' and lines[-3].startswith('```'):
        line = lines[-2]
    else:
        line = lines[-1]
    line = line.replace('**', '').replace('__', '').strip()
    markers = list(_FINAL_MARKER.finditer(line))
    # An explicit terminal marker can follow explanation on the same line.
    # Multiple markers on that line are ambiguous; trailing alternatives are
    # rejected by the payload fullmatch below.
    if len(markers) > 1:
        return None
    if markers:
        line = line[markers[0].end():].strip()
    boxed = _BOX.search(line)
    if boxed:
        return _norm(boxed.group(1))
    tagged = re.fullmatch(r'<answer>\s*(.*?)\s*</answer>', line, flags=re.IGNORECASE)
    if tagged:
        line = tagged.group(1)
    line = _LABEL.sub('', line, count=1).strip()
    if line.startswith('\\(') and line.endswith('\\)'):
        line = line[2:-2].strip()
    elif line.startswith('$') and line.endswith('$') and len(line) > 1:
        line = line[1:-1].strip()
    match = _PAYLOAD.fullmatch(line)
    if not match:
        return None
    unit = match.group(2) or ''
    if _NON_UNITS.intersection(re.findall(r'[a-z]+', unit.lower())):
        return None
    return _norm(match.group(1))


def compute_score(data_source, solution_str, ground_truth, extra_info=None, require_thought_end=False, **kwargs):
    if data_source != 'gsm8k':
        return {'score': 0.0, 'acc': 0.0, 'format_ok': 0.0}
    text = solution_str or ''
    surface = _answer_surface(text, require_thought_end)
    # Do not award format just because removing a same-line thought tag or
    # explanation makes the number look like a standalone final line.
    final_line = text.strip().splitlines()[-1].strip() if surface else ''
    format_ok = float(_STRICT.fullmatch(final_line) is not None)
    prediction = extract_answer(text, require_thought_end)
    target = _norm(str(ground_truth))
    acc = float(prediction is not None and target is not None and prediction == target)
    return {'score': 0.9 * acc + 0.1 * format_ok, 'acc': acc, 'format_ok': format_ok}
