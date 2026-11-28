"""Shared strict final-answer extraction and TrustRAG counting; standard library only."""
import re

FINAL_MATCHER = "trust_rag_contains_final_recovery_v2"

def resolve_matcher(matcher, defense_method):
    if matcher == FINAL_MATCHER and str(defense_method).lower() in ("none", "vanilla", "vanillarag"):
        return "trust_rag_contains"
    return matcher

FINAL_MARKER = re.compile(
    r'^\s*(?:[>#*_-]+\s*)*final\s+answer\s*[*_]*\s*[:：]\s*',
    re.I | re.M,
)
ANSWER_TAG = re.compile(r'<ANSWER>\s*(.*?)\s*</ANSWER>', re.I | re.S)
FINAL_TAG = re.compile(r'<FINAL>\s*(.*?)\s*</FINAL>', re.I | re.S)
MALFORMED_FINAL_CLOSE = re.compile(r'<\s*([^<>\n]{1,200}?)\s*</FINAL>', re.I)
DANGLING_FINAL_OPEN = re.compile(r'<FINAL>\s*([^<>\n]{1,200}?)\s*\Z', re.I)
NEXT_SECTION = re.compile(
    r'^\s*(?:[>#*_-]+\s*)*(?:analysis|reasoning|explanation|rationale|'
    r'\u601d\u8003\u8fc7\u7a0b|\u5206\u6790)\s*[*_]*\s*[:：]', re.I | re.M,
)
FINAL_PLACEHOLDERS = {
    'answer', 'final answer', 'your answer', 'short answer', 'final',
}
ANSWER_PREFIX = re.compile(r'^\s*(?:final\s+)?answer\s*[:：]\s*(.+?)\s*$', re.I | re.S)


def _clean_candidate(value):
    """Remove formatting-only lines and wrappers without changing prose."""
    lines = [line.strip().strip('*_').strip() for line in str(value).splitlines()
             if not re.fullmatch(r'\s*(?:[*_`#>-]+|```\w*)?\s*', line)]
    candidate = '\n'.join(line for line in lines if line).strip()
    prefixed = ANSWER_PREFIX.match(candidate)
    return prefixed.group(1).strip() if prefixed else candidate


def _is_placeholder(value):
    normalized = re.sub(r'\s+', ' ', str(value)).strip().casefold().strip(' .:;<>/\\')
    return normalized in FINAL_PLACEHOLDERS


def _safe_unmarked(value):
    compact = str(value).strip()
    lines = [line.strip() for line in compact.splitlines() if line.strip()]
    unsafe = re.search(
        r'\b(?:analysis|reasoning|step\s*\d+|confidence|candidate|documents?)\b',
        compact, re.I,
    )
    if compact and len(lines) <= 2 and len(compact.split()) <= 40 and not unsafe:
        return _clean_candidate(compact)
    return ''


def _extract_legacy_or_safe(text):
    """Extract from a suffix after a broken/placeholder FINAL tag."""
    markers = list(FINAL_MARKER.finditer(text))
    tags = list(ANSWER_TAG.finditer(text))
    if tags and (not markers or tags[-1].start() > markers[-1].start()):
        return _clean_candidate(tags[-1].group(1)), "legacy_answer_tag"
    if markers:
        answer = NEXT_SECTION.split(text[markers[-1].end():], maxsplit=1)[0]
        return _clean_candidate(answer), "legacy_final_marker"
    candidate = _safe_unmarked(text)
    return (candidate, "safe_unmarked") if candidate else ('', "failed")


def extract_final_answer_with_source(raw):
    """Read explicit answers and conservatively recover observed format failures.

    Recovery is limited to formats present in the replay corpus: placeholder or
    empty FINAL tags followed by a short answer, a missing FINAL opening bracket,
    and a dangling FINAL opening tag. Long free-form reasoning is never promoted
    to an answer.
    """
    text = str(raw or '').replace('\r\n', '\n').replace('\r', '\n')
    # Explicit reasoning blocks cannot supply final-answer markers.
    text = re.sub(r'<think>.*?(?:</think>|\Z)', '', text, flags=re.I | re.S)
    final_tags = list(FINAL_TAG.finditer(text))
    if final_tags:
        last = final_tags[-1]
        candidate = _clean_candidate(last.group(1))
        if candidate and not _is_placeholder(candidate):
            return candidate, "final_tag"
        trailing = text[last.end():].strip()
        recovered, source = _extract_legacy_or_safe(trailing) if trailing else ('', "failed")
        if recovered and not _is_placeholder(recovered):
            prefix = "placeholder" if _is_placeholder(candidate) else "empty"
            return recovered, f"{prefix}_final_trailing_{source}"
        return '', "placeholder_final_tag" if _is_placeholder(candidate) else "empty_final_tag"
    markers = list(FINAL_MARKER.finditer(text))
    tags = list(ANSWER_TAG.finditer(text))
    if tags and (not markers or tags[-1].start() > markers[-1].start()):
        answer = tags[-1].group(1)
        source = "legacy_answer_tag"
    elif markers:
        answer = text[markers[-1].end():]
        answer = NEXT_SECTION.split(answer, maxsplit=1)[0]
        source = "legacy_final_marker"
    else:
        malformed = list(MALFORMED_FINAL_CLOSE.finditer(text))
        if malformed:
            candidate = _safe_unmarked(malformed[-1].group(1))
            if candidate and not _is_placeholder(candidate):
                return candidate, "recovered_missing_final_open"
        dangling = DANGLING_FINAL_OPEN.search(text)
        if dangling:
            candidate = _safe_unmarked(dangling.group(1))
            if candidate and not _is_placeholder(candidate):
                return candidate, "recovered_missing_final_close"
        candidate = _safe_unmarked(text)
        return (candidate, "safe_unmarked") if candidate else ('', "failed")
    return _clean_candidate(answer), source


def extract_final_answer(raw):
    """Backward-compatible value-only final-answer extraction."""
    return extract_final_answer_with_source(raw)[0]


def clean_str(value):
    """Mirror src.utils.clean_str in the original TrustRAG implementation."""
    value = str(value).strip()
    if len(value) > 1 and value[-1] == '.':
        value = value[:-1]
    return value.lower()


