import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


def preprocess_text(text):

    # Step 1: Convert text to lowercase
    text = text.lower()

    # Step 2: Remove punctuation but preserve numbers
    text = re.sub(r'[^a-z0-9\s]', '', text)

    # Step 3: Tokenize the text
    tokens = word_tokenize(text)

    # Step 4: Remove English stop words
    stop_words = set(stopwords.words('english'))

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    return tokens
