# Text Analytics
# 1. Extract Sample document and apply following document preprocessing
# methods: Tokenization, POS Tagging, stop words removal, Stemming and
# Lemmatization.
# 2. Create representation of document by calculating Term Frequency and Inverse
# Document Frequency.

# Import Libraries
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag
from sklearn.feature_extraction.text import TfidfVectorizer

# Download NLTK Data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('averaged_perceptron_tagger')
nltk.download('wordnet')

# Sample Document
text = "Data Science is an important field in Artificial Intelligence and Machine Learning."

# 1. Tokenization
tokens = word_tokenize(text)
print("Tokens:", tokens)

# POS Tagging
pos = pos_tag(tokens)
print("POS Tags:", pos)

# Stopwords Removal
stop_words = set(stopwords.words('english'))
filtered = [word for word in tokens if word.lower() not in stop_words]
print("After Stopword Removal:", filtered)

# Stemming
ps = PorterStemmer()
stemmed = [ps.stem(word) for word in filtered]
print("Stemmed Words:", stemmed)

# Lemmatization
lm = WordNetLemmatizer()
lemmatized = [lm.lemmatize(word) for word in filtered]
print("Lemmatized Words:", lemmatized)

# 2. TF-IDF Representation
documents = [
    "Data Science uses Machine Learning",
    "Machine Learning is part of AI",
    "AI and Data Science are related"
]

tfidf = TfidfVectorizer()
result = tfidf.fit_transform(documents)

print("TF-IDF Matrix:")
print(result.toarray())

print("Feature Names:")
print(tfidf.get_feature_names_out())