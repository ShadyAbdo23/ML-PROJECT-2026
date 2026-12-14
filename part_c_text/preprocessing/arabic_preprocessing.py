"""
Bonus - Arabic text preprocessing for the Arabic tweets sentiment task (ASTD dataset).

Arabic needs steps that English does not:
  - diacritics (tashkeel) and tatweel are decoration, not meaning
  - the same word is written with different letter forms (أ / إ / آ / ا, ى / ي, ة / ه)
  - Egyptian tweets stretch letters for emphasis ("حلوووو")
  - hashtags carry words joined with "_" (#ثورة_يناير)
  - the standard (NLTK) stopword list contains negation words, which flip the sentiment
"""

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem.isri import ISRIStemmer

nltk.download("stopwords", quiet=True)

DIACRITICS = re.compile(r"[ؗ-ًؚ-ْٰ]")   # fatha, damma, kasra, shadda, sukun, ...
TATWEEL = "ـ"                                               # the stretching character "ـ"
URLS = re.compile(r"https?://\S+|www\.\S+")
MENTIONS = re.compile(r"@\w+")
HTML_TAGS = re.compile(r"<.*?>")
REPEATED_LETTERS = re.compile(r"(.)\1{2,}")                      # 3 or more times the same character
NON_ARABIC = re.compile(r"[^ء-ي\s]")                   # keeps only the Arabic letters ء ... ي


def normalize_arabic(text):
    """Write the same letter in one way only."""
    text = re.sub("[إأآا]", "ا", text)
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")
    text = text.replace("ؤ", "و")
    text = text.replace("ئ", "ي")
    return text


# Negation words must stay: "الفيلم مش حلو" (not good) would become "فيلم حلو" (good) without them
NEGATION_WORDS = {normalize_arabic(w) for w in
                  ["لا", "لم", "لن", "ليس", "ليست", "لست", "ما", "مش", "مو", "غير", "بدون", "ولا", "فلا", "الا", "إلا", "ألا"]}

# NLTK's list is Modern Standard Arabic; the tweets are Egyptian, so a few very common dialect words are added
EGYPTIAN_STOPWORDS = ["ده", "دي", "دا", "دول", "اللي", "علشان", "عشان", "كده", "كدا", "يعني", "بقى", "بقي",
                      "احنا", "انا", "انت", "انتي", "هو", "هي", "هما", "ايه", "فيه", "فى", "اه", "يا"]

STOPWORDS = ({normalize_arabic(w) for w in stopwords.words("arabic")} | set(EGYPTIAN_STOPWORDS)) - NEGATION_WORDS

stemmer = ISRIStemmer()


def preprocess_arabic(text, stem=False):
    """Clean one Arabic tweet. With stem=True every word is also reduced to its root (ISRI stemmer)."""
    text = str(text)
    text = URLS.sub(" ", text)
    text = MENTIONS.sub(" ", text)
    text = HTML_TAGS.sub(" ", text)
    text = text.replace("#", " ").replace("_", " ")     # keep the words of the hashtag
    text = DIACRITICS.sub("", text)
    text = text.replace(TATWEEL, "")
    text = normalize_arabic(text)
    text = REPEATED_LETTERS.sub(r"\1\1", text)           # "حلوووو" -> "حلوو"
    text = NON_ARABIC.sub(" ", text)                     # numbers, punctuation, Latin letters, emojis

    words = [w for w in text.split() if w not in STOPWORDS and len(w) > 1]
    if stem:
        words = [stemmer.stem(w) for w in words]
    return " ".join(words)
