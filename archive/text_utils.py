"""
text_utils.py
Shared text-cleaning helpers used by BOTH the notebook (training) and app.py (deployment).
Using the exact same functions in both places avoids train/serve mismatch.
"""
import re
import html

import nltk
import emoji
import contractions
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer

# One-time downloads (quiet; safe to call repeatedly)
for _pkg in ("stopwords", "wordnet", "omw-1.4"):
    nltk.download(_pkg, quiet=True)

# Negation words carry sentiment ("not good"), so we must NOT remove them.
KEEP_WORDS = {"not", "no", "nor", "never"}
STOP_WORDS = set(stopwords.words("english")) - KEEP_WORDS

_lemmatizer = WordNetLemmatizer()
_tokenizer = RegexpTokenizer(r"[a-z]+")   # letters only -> also strips numbers/punctuation


def preprocess_text(text: str) -> str:
    """Full cleaning pipeline for the RNN / LSTM models."""
    text = str(text)
    text = html.unescape(text)                        # &amp; -> &
    text = re.sub(r"<.*?>", " ", text)                # HTML tags
    text = re.sub(r"(http\S+|www\.\S+)", " ", text)   # URLs
    text = re.sub(r"@\w+", " ", text)                 # user mentions
    text = text.replace("\u2019", "'").replace("\u2018", "'")   # curly apostrophes
    text = emoji.demojize(text, delimiters=(" ", " "))          # emoji -> words
    text = text.replace("_", " ")
    text = contractions.fix(text)                     # don't -> do not
    text = text.lower()                               # lowercase
    text = text.replace("#", " ")                     # keep hashtag WORD, drop '#'
    text = re.sub(r"[^a-z\s]", " ", text)             # numbers + punctuation
    text = re.sub(r"\s+", " ", text).strip()          # extra spaces
    tokens = _tokenizer.tokenize(text)                # tokenize
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]   # stopwords
    tokens = [_lemmatizer.lemmatize(t) for t in tokens]                  # lemmatize
    return " ".join(tokens)


def light_clean(text: str) -> str:
    """Light cleaning for BERT/DistilBERT (keeps case, punctuation, stopwords, negations)."""
    text = str(text)
    text = html.unescape(text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"(http\S+|www\.\S+)", " ", text)
    text = re.sub(r"@\w+", "@user", text)             # anonymise mentions
    text = text.replace("#", "")                      # keep the hashtag word
    text = emoji.demojize(text, delimiters=(" ", " ")).replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text
