"""Synonym-based query expansion for BM25.

expand_with_synonyms("Which films directed by Christopher Nolan won an award?")
returns the original query followed by synonyms of its content words, e.g.
"Which films ... award? movie film picture direct target aim ..."
"""
import re

import nltk

# ---- Settings (change these to experiment) ---------------------------------
MAX_SYNONYMS_PER_WORD = 5   # at most this many synonyms are added per query word
MAX_MEANINGS_PER_WORD = 5   # only use the first N WordNet meanings of a word
MIN_SYNONYM_LENGTH = 3      # ignore very short synonyms such as "r"

# ---- Load the NLTK data (downloaded automatically the first time) ----------
for _name, _path in [("stopwords", "corpora/stopwords"),
                     ("wordnet", "corpora/wordnet"),
                     ("omw-1.4", "corpora/omw-1.4")]:
    try:
        nltk.data.find(_path)
    except LookupError:
        nltk.download(_name, quiet=True)

from nltk.corpus import stopwords, wordnet  # noqa: E402  (after the downloads)

STOPWORDS = set(stopwords.words("english"))


def get_synonyms(word):
    """Return a list of synonyms for one word, using WordNet."""
    word = word.lower()
    synonyms = []
    # WordNet lists the most common meaning of a word first.
    for synset in wordnet.synsets(word)[:MAX_MEANINGS_PER_WORD]:
        for lemma in synset.lemma_names():
            lemma = lemma.lower()
            if "_" in lemma:                      # skip multi-word phrases
                continue
            if len(lemma) < MIN_SYNONYM_LENGTH:   # skip tiny terms
                continue
            if lemma == word or lemma in synonyms:
                continue                          # skip the word itself and duplicates
            synonyms.append(lemma)
            if len(synonyms) >= MAX_SYNONYMS_PER_WORD:
                return synonyms
    return synonyms


def expand_with_synonyms(query):
    """Return the query followed by the synonyms of its content words."""
    added = []
    for token in re.findall(r"[A-Za-z0-9']+", query):
        if token.lower() in STOPWORDS or token.isdigit():
            continue
        for synonym in get_synonyms(token):
            if synonym not in added:
                added.append(synonym)
    if not added:
        return query
    return query + " " + " ".join(added)
