"""Native PFML3 translation prompts for Translate PLaMo 3 Sub."""

import re

from configs.model_catalog import normalize_language

_LANGUAGES = dict(zip(
    ("arabic azerbaijani armenian basque belarusian bengali bulgarian burmese "
     "catalan cebuano croatian dutch english estonian french georgian german "
     "gujarati hebrew hindi hungarian indonesian italian japanese javanese kazakh "
     "khmer korean latvian lithuanian malay malayalam marathi nepali persian "
     "polish punjabi russian serbian sinhala slovak slovenian spanish swahili "
     "tagalog tamil telugu thai urdu uzbek vietnamese").split(),
    ("ar az hy eu be bn bg my ca ceb hr nl en et fr ka de gu he hi hu id it "
     "ja jv kk km ko lv lt ms ml mr ne fa pl pa ru sr si sk sl es sw tl ta te "
     "th ur uz vi").split(),
))
_LANGUAGES.update({"chinese": "zh-hans", "chinese (simplified)": "zh-hans", "cmn": "zh-hans",
                   "chinese (traditional)": "zh-hant", "zh": "zh-hans",
                   "simplified chinese": "zh-hans", "traditional chinese": "zh-hant"})


def language_code(value: str) -> str:
    value = normalize_language(str(value))
    value = _LANGUAGES.get(value, value)
    if not re.fullmatch(r"[a-z]{2,3}(?:-[a-z]{2,8})?", value):
        raise ValueError(f"Invalid PLaMo language: {value!r}")
    return value


def build_prompt_parts(text: str, source: str, target: str, history_source: str,
                       history_translation: str, context_limit: int, template: str,
                       *, plamo_style: str | None = None, plamo_gender: str | None = None):
    """Return (text, parse_special) segments, preserving literal user text."""
    source, target = language_code(source), language_code(target)
    parts = [("<|plamo:bos|><|plamo:tag|>dataset<|plamo:msg|>translation", True)]
    fields = []
    for name in ("gender", "style"):
        value = {"gender": plamo_gender, "style": plamo_style}[name]
        if value is None:
            match = re.search(rf"(?im)^\s*{name}\s*:\s*([^\n.]+)", template)
            if match:
                fields.append(f"{name}: {match.group(1).strip()}")
        else:
            value = " ".join(value.splitlines()).strip()
            if value:
                fields.append(f"{name}: {value}")
    if fields:
        parts.extend([("<|plamo:tag|>context<|plamo:msg|>", True), ("\n".join(fields), False)])
    input_tag = f"<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>{source}<|plamo:msg|>"
    output_tag = f"<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{target}<|plamo:msg|>"
    sources, translations = history_source.splitlines(), history_translation.splitlines()
    if context_limit and len(sources) == len(translations):
        # Keep whole recent pairs only; never silently truncate a subtitle.
        pairs = []
        remaining = context_limit * 160
        for old_source, old_translation in reversed(list(zip(sources, translations))[-context_limit:]):
            size = len(old_source) + len(old_translation)
            if size > remaining:
                break
            pairs.append((old_source, old_translation))
            remaining -= size
        for old_source, old_translation in reversed(pairs):
            parts.extend([(input_tag, True), (old_source, False), (output_tag, True), (old_translation, False)])
    parts.extend([(input_tag, True), (text, False), (output_tag, True)])
    return parts
