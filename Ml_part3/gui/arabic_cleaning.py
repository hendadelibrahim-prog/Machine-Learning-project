import re
import html
import nltk
from nltk.corpus import stopwords

try:
    arabic_stopwords_raw = stopwords.words("arabic")
except LookupError:
    nltk.download("stopwords", quiet=True)
    arabic_stopwords_raw = stopwords.words("arabic")

# Diacritics (tashkeel): fatha, damma, kasra, tanween, shadda, sukun, dagger alef, Quranic marks
tashkeel_pattern = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
tatweel = "ـ"  # the stretching character, e.g. "عـــربي"
alef_pattern = re.compile(r"[أإآٱ]")
html_tag_pattern = re.compile(r"<[^>]+>")
url_pattern = re.compile(r"https?://\S+|www\.\S+")

# Only Arabic letters (without tatweel). Anything else is a separator, so digits
# (0-9 and ٠-٩), punctuation (، ؛ ؟ . ! « ») and English letters are removed here.
arabic_word_pattern = re.compile(r"[ء-غف-ي]+")


def normalize_arabic(text):
    text = tashkeel_pattern.sub("", text)
    text = text.replace(tatweel, "")
    text = alef_pattern.sub("ا", text)
    return text


# The stopword list itself has hamzas and diacritics ("إلى", "أبٌ"), so it must be
# normalized the same way as the text, otherwise "الى" in the text never matches it.
stop_words = {normalize_arabic(word) for word in arabic_stopwords_raw}


def clean_arabic(text, remove_stopwords=True):
    if not isinstance(text, str):
        return ""

    text = html.unescape(text)
    text = html_tag_pattern.sub(" ", text)
    text = url_pattern.sub(" ", text)

    text = normalize_arabic(text)

    words = arabic_word_pattern.findall(text)

    if remove_stopwords:
        words = [word for word in words if word not in stop_words]

    return " ".join(words)
