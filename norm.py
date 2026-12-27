"""文本规范化与答案匹配。训练、校验和评测共用同一实现，避免口径漂移。"""
import re
import unicodedata

_ARTICLES = {"a", "an", "the"}
_INVISIBLE = {"\u200b", "\u200c", "\u200d", "\ufeff"}


def nfc(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def normalize(text, lang="en"):
    """NFKC、小写、标点作词界，保留数字内部的点和逗号。保留组合音符（声调）。"""
    text = unicodedata.normalize("NFKC", text).casefold()
    chars = []
    for i, c in enumerate(text):
        numeric = (c in ".," and 0 < i < len(text) - 1
                   and text[i - 1].isdecimal() and text[i + 1].isdecimal())
        if c in _INVISIBLE:
            continue
        chars.append(" " if unicodedata.category(c).startswith("P") and not numeric else c)
    words = "".join(chars).split()
    if lang == "en":
        words = [w for w in words if w not in _ARTICLES]
    return " ".join(words)
