import re
import html
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer

nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english"))
tokenizer = RegexpTokenizer(r"[A-Za-z]+")


def clean_text(text):
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    words = tokenizer.tokenize(text)
    words = [word for word in words if word not in stop_words]
    return " ".join(words)