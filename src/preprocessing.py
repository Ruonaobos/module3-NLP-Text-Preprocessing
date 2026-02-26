import pandas as pd
import re
import string
import html
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# Download required NLTK resources
nltk.download('punkt_tab')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('stopwords')

# Load dataset
df = pd.read_csv("data.csv")

# Confirm text column exists
print("Columns:", df.columns)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    
    # Handle missing values
    if pd.isnull(text):
        return ""
    
    # Convert HTML entities (&amp;)
    text = html.unescape(text)

    # 1️ Lowercasing
    text = text.lower()
    
    # Remove mentions (@username)
    text = re.sub(r'@\w+', '', text)
    
    # 2️ Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)

    # Remove emojis
    text = re.sub(r'[^\x00-\x7F]+', '', text)
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenization
    words = nltk.word_tokenize(text)
    
    # 3️ Lemmatization
    words = [lemmatizer.lemmatize(word) for word in words]

    # Remove stop words
    words = [word for word in words if word not in stop_words]
    
    return " ".join(words)

# Apply preprocessing
df["cleaned_text"] = df["text"].apply(preprocess_text)

# Show before vs after
print("\nSample comparison:")
print(df[["text", "cleaned_text"]].head())

# Save cleaned dataset
df.to_csv("cleaned_data.csv", index=False)

print("\n✅ Cleaning complete. Saved as cleaned_data.csv")

from collections import Counter

# Combine all cleaned text
all_words = " ".join(df["cleaned_text"]).split()

word_freq = Counter(all_words)

print("\nTop 20 Most Common Words:")
print(word_freq.most_common(20))

from textblob import TextBlob

def get_sentiment(text):
    analysis = TextBlob(text)
    return analysis.sentiment.polarity

df["sentiment_score"] = df["cleaned_text"].apply(get_sentiment)

# Convert score to label
def label_sentiment(score):
    if score > 0:
        return "Positive"
    elif score < 0:
        return "Negative"
    else:
        return "Neutral"

df["sentiment_label"] = df["sentiment_score"].apply(label_sentiment)

print(df[["cleaned_text", "sentiment_score", "sentiment_label"]].head())