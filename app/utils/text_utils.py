"""
Module B1 - Text Preprocessing
Cleaning utilities applied to reviews / chat text before vectorization.

Uses NLTK for stopwords + lemmatization. Falls back gracefully to a small
built-in stopword list if NLTK data hasn't been downloaded yet, so the API
never crashes at request time because of a missing corpus.
"""
import re
import string

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    _NLTK_OK = True
except ImportError:
    _NLTK_OK = False

_FALLBACK_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am", "i", "you",
    "he", "she", "it", "we", "they", "this", "that", "to", "of", "in", "on",
    "for", "and", "or", "but", "with", "as", "at", "by", "from", "so", "if",
    "not", "no", "do", "does", "did", "have", "has", "had", "will", "would",
    "can", "could", "my", "your", "our", "their", "im", "its",
}

_lemmatizer = None
_stopword_set = None


def _ensure_nltk_ready():
    """Lazily download required NLTK corpora once, then cache in-process."""
    global _lemmatizer, _stopword_set
    if _stopword_set is not None:
        return
    if not _NLTK_OK:
        _stopword_set = _FALLBACK_STOPWORDS
        return
    try:
        _stopword_set = set(stopwords.words("english"))
        _lemmatizer = WordNetLemmatizer()
        _lemmatizer.lemmatize("test")  # triggers wordnet load / raises if missing
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
            _stopword_set = set(stopwords.words("english"))
            _lemmatizer = WordNetLemmatizer()
        except Exception:
            _stopword_set = _FALLBACK_STOPWORDS
            _lemmatizer = None


def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/numbers, remove stopwords, and lemmatize."""
    _ensure_nltk_ready()
    text = text.lower().strip()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in _stopword_set and len(t) > 1]
    if _lemmatizer is not None:
        tokens = [_lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def basic_normalize(text: str) -> str:
    """Lighter-weight cleaning used for the chatbot (keeps more words intact)."""
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text)
