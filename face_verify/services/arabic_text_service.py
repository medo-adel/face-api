# arabic_text_service.py — Arabic text normalization + WER, with no external dependencies.
#
# Why this exists (the lesson from Speech AI From Scratch): Whisper's
# BasicTextNormalizer with its defaults replaces every Unicode mark with a
# space, so a diacritised Arabic word such as كَتَبَ becomes three "words"
# (ك ت ب) and scores 3 WER errors against the correct كتب.  Diacritics must
# be *removed*, never turned into spaces, before scoring.  The same ordering
# matters for TTS: numbers must become words before any diacritisation step.
import re
import unicodedata

# Arabic diacritics (tashkeel): fatha, damma, kasra, sukun, shadda, tanwin,
# superscript alef, Qur'anic marks, etc.  Category Mn covers them, but we list
# the Arabic block explicitly so we never strip marks from other scripts.
_DIACRITICS_RE = re.compile(
    "[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06dc\u06df-\u06e4\u06e7\u06e8\u06ea-\u06ed]"
)
_TATWEEL = "\u0640"  # kashida ـ

_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

_ALEF_FORMS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})
# Optional, lossy unifications.  Off by default for WER (they can hide real
# spelling differences); useful for search / phrase matching.
_LOOSE_FORMS = str.maketrans({"ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي"})

_ONES = [
    "صفر", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة",
    "ستة", "سبعة", "ثمانية", "تسعة", "عشرة", "أحد عشر", "اثنا عشر",
    "ثلاثة عشر", "أربعة عشر", "خمسة عشر", "ستة عشر", "سبعة عشر",
    "ثمانية عشر", "تسعة عشر",
]
_TENS = ["", "", "عشرون", "ثلاثون", "أربعون", "خمسون", "ستون", "سبعون", "ثمانون", "تسعون"]
_HUNDREDS = [
    "", "مائة", "مائتان", "ثلاثمائة", "أربعمائة", "خمسمائة",
    "ستمائة", "سبعمائة", "ثمانمائة", "تسعمائة",
]
_SCALES = [(1_000_000, "مليون", "مليونان", "ملايين"), (1_000, "ألف", "ألفان", "آلاف")]


def remove_diacritics(text: str) -> str:
    """Remove tashkeel without inserting spaces (كَتَبَ -> كتب, one word)."""
    return _DIACRITICS_RE.sub("", text or "")


def _under_1000(n: int) -> str:
    parts = []
    hundreds, rest = divmod(n, 100)
    if hundreds:
        parts.append(_HUNDREDS[hundreds])
    if rest:
        if rest < 20:
            parts.append(_ONES[rest])
        else:
            tens, ones = divmod(rest, 10)
            if ones:
                parts.append(f"{_ONES[ones]} و{_TENS[tens]}")
            else:
                parts.append(_TENS[tens])
    return " و".join(parts)


def number_to_arabic_words(n: int) -> str:
    """Convert an integer (0 .. 999,999,999) to Arabic words for TTS.

    Examples: 5 -> خمسة, 21 -> واحد وعشرون, 2020 -> ألفان وعشرون.
    Note: years are often read as pairs (عشرون عشرون) in speech; that is a
    product decision, so callers can pre-format years if they want that.
    """
    n = int(n)
    if n < 0:
        return "سالب " + number_to_arabic_words(-n)
    if n == 0:
        return _ONES[0]
    if n >= 1_000_000_000:
        return str(n)  # out of supported range: leave digits rather than guess
    parts = []
    for value, singular, dual, plural in _SCALES:
        count, n = divmod(n, value)
        if not count:
            continue
        if count == 1:
            parts.append(singular)
        elif count == 2:
            parts.append(dual)
        elif count <= 10:
            parts.append(f"{_under_1000(count)} {plural}")
        else:
            parts.append(f"{_under_1000(count)} {singular}")
    if n:
        parts.append(_under_1000(n))
    return " و".join(parts)


def verbalize_numbers(text: str) -> str:
    """Replace digit runs with Arabic words (for TTS input).

    Handles integers, decimals (3.5 -> ثلاثة فاصلة خمسة) and percentages
    (50% / ٥٠٪ -> خمسون بالمائة).  Runs before diacritisation, always.
    """
    text = (text or "").translate(_ARABIC_INDIC)

    def _percent(match: re.Match) -> str:
        return f"{number_to_arabic_words(int(match.group(1)))} بالمائة"

    text = re.sub(r"(\d+)\s*[%٪]", _percent, text)

    def _decimal(match: re.Match) -> str:
        whole, frac = match.group(1), match.group(2)
        frac_words = " ".join(_ONES[int(d)] for d in frac)
        return f"{number_to_arabic_words(int(whole))} فاصلة {frac_words}"

    text = re.sub(r"(\d+)[.,](\d+)", _decimal, text)
    return re.sub(r"\d+", lambda m: number_to_arabic_words(int(m.group(0))), text)


def normalize_arabic(
    text: str,
    purpose: str = "wer",
    *,
    remove_tashkeel: bool = True,
    unify_alef: bool = True,
    loose: bool = False,
) -> str:
    """Normalize Arabic (and mixed) text for a purpose.

    purpose="wer": scoring form — diacritics removed, punctuation dropped,
        digits kept as Western digits, whitespace collapsed.
    purpose="tts": spoken form — numbers verbalized first, punctuation kept
        as pauses, diacritics preserved unless remove_tashkeel is set
        explicitly by the caller via purpose default below.
    purpose="general": light cleanup only.
    """
    if purpose not in {"wer", "tts", "general"}:
        raise ValueError("purpose must be one of: wer, tts, general")
    out = unicodedata.normalize("NFKC", text or "")
    out = out.replace(_TATWEEL, "")

    if purpose == "tts":
        # Numbers first, diacritics second — reversing this order is the
        # classic Arabic TTS bug (a diacritiser may delete/mangle numerals).
        out = verbalize_numbers(out)
        if remove_tashkeel:
            out = remove_diacritics(out)
        out = re.sub(r"[^\w\s\u0600-\u06ff.,!?؟،؛:()\-]", " ", out)
        return re.sub(r"\s+", " ", out).strip()

    out = out.translate(_ARABIC_INDIC)
    if remove_tashkeel:
        out = remove_diacritics(out)
    if unify_alef:
        out = out.translate(_ALEF_FORMS)
    if loose:
        out = out.translate(_LOOSE_FORMS)
    out = out.lower()
    if purpose == "wer":
        # Drop punctuation/symbols entirely — never replace marks with
        # spaces inside a word; diacritics are already gone by now.
        out = "".join(
            ch if (ch.isalnum() or ch.isspace()) else " " for ch in out
        )
    return re.sub(r"\s+", " ", out).strip()


def _align(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Word-level Levenshtein alignment -> (substitutions, deletions, insertions)."""
    rows, cols = len(ref) + 1, len(hyp) + 1
    # dp[i][j] = (cost, subs, dels, ins) for ref[:i] vs hyp[:j]
    dp = [[None] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = (i, 0, i, 0)
    for j in range(cols):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, rows):
        for j in range(1, cols):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                continue
            sub = dp[i - 1][j - 1]
            dele = dp[i - 1][j]
            ins = dp[i][j - 1]
            candidates = [
                (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                (dele[0] + 1, dele[1], dele[2] + 1, dele[3]),
                (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
            ]
            dp[i][j] = min(candidates, key=lambda c: c[0])
    _, subs, dels, ins = dp[len(ref)][len(hyp)]
    return subs, dels, ins


def word_error_rate(reference: str, hypothesis: str, *, normalize: bool = True) -> dict:
    """Compute WER with Arabic-safe normalization by default.

    كَتَبَ vs كتب -> WER 0.0 (one correct word), not 3 errors.
    """
    ref_text = normalize_arabic(reference, "wer") if normalize else (reference or "").strip()
    hyp_text = normalize_arabic(hypothesis, "wer") if normalize else (hypothesis or "").strip()
    ref_words = ref_text.split()
    hyp_words = hyp_text.split()
    if not ref_words:
        raise ValueError("reference must contain at least one word")
    subs, dels, ins = _align(ref_words, hyp_words)
    errors = subs + dels + ins
    return {
        "wer": round(errors / len(ref_words), 4),
        "errors": errors,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "reference_words": len(ref_words),
        "hypothesis_words": len(hyp_words),
        "normalized_reference": ref_text,
        "normalized_hypothesis": hyp_text,
        "normalizer": "arabic-safe-v1" if normalize else "none",
    }


def phrase_similarity(expected: str, heard: str) -> float:
    """0..1 similarity between an expected spoken phrase and a transcript."""
    ref = normalize_arabic(expected, "wer", loose=True).split()
    hyp = normalize_arabic(heard, "wer", loose=True).split()
    if not ref or not hyp:
        return 0.0
    subs, dels, ins = _align(ref, hyp)
    errors = subs + dels + ins
    return round(max(0.0, 1.0 - errors / max(len(ref), len(hyp))), 4)
