"""Hinglish + English excitement lexicon scorer for gaming clips."""

from __future__ import annotations

import re

from clipper.transcriber import WordTiming

_LEXICON = [
    (r"oh my (god|gosh)|omg|oh shit|holy (shit|crap|fuck|hell)?|no way|wtf|oh no+|nooo+", 3.0),
    (r"let'?s go+|insane|crazy|bruh|yooo+|ayo|sheesh|goat|clip (it|that)", 2.0),
    (r"run|watch out|behind you|help|police|cops?|chase|swat|shoot|shot|kill|dead|die", 2.0),
    (r"boom|blast|crash|fire|bomb|grenade|rocket|flip|scream", 2.0),
    (r"are+ yaar|arre+|are bhai|oye+|abe+|bhaag\w*|bhago|bachao|pulis|police wale|maar\w*|gaya|goli\w*|dhamaka|uff+|oh teri|kya baat|zabardast|pagal|mast|jhakaas", 2.2),
]
_PATTERNS = [(re.compile(p, re.I), w) for p, w in _LEXICON]


def score_excitement(words: list[WordTiming], duration: float) -> float:
    """Return 0.0..1.0 excitement density from spoken Hinglish/English words."""
    if not words or duration <= 0:
        return 0.0
    total = 0.0
    texts = [w.word.strip(".,!?").lower() for w in words]

    for i, txt in enumerate(texts):
        w_score = 0.0
        for rx, wt in _PATTERNS:
            if rx.fullmatch(txt):
                w_score = max(w_score, wt)
        # Check 2-word and 3-word phrases
        for n in (2, 3):
            if i + n <= len(texts):
                phrase = " ".join(texts[i : i + n])
                for rx, wt in _PATTERNS:
                    if rx.fullmatch(phrase):
                        w_score = max(w_score, wt)
        if words[i].word.strip().endswith("!"):
            w_score += 0.5
        total += w_score

    density = total / max(duration / 8.0, 1.0)
    return float(min(1.0, density / 4.0))
