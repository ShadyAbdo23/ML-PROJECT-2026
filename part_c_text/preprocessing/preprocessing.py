
import re
import html
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)

stop_words = set(stopwords.words('english'))
negation_words = {'not', 'no', 'nor'}
stop_words = stop_words - negation_words

def preprocess_text(text):
    text = html.unescape(str(text))
    text = re.sub(r'<.*?>', ' ', text)
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)

    words = text.split()
    words = [word for word in words if word not in stop_words]

    text = ' '.join(words)
    text = re.sub(r'\s+', ' ', text).strip()

    return text
