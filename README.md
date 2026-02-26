# MODULE 3 - NLP TEXT PREPROCESSING AND SENTIMENT ANALYSIS

Customer Support Tweets – Cleaning, Word Frequency & Lexicon-based Sentiment

## 📌 Project Overview

This project applies fundamental **Natural Language Processing (NLP)** techniques to customer support messages posted on Twitter (now X).

**Goals**

- Clean noisy social media text (mentions, URLs, emojis, HTML, punctuation)
- Apply standard preprocessing steps: lowercasing, tokenization, stopword removal, lemmatization
- Extract most frequent words to understand common customer issues
- Perform basic **sentiment analysis** using TextBlob polarity scores
- Save a cleaned version of the dataset with sentiment labels

Dataset: Customer support tweets [Kaggle Customer Support on Twitter dataset](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter))

## 🛠 Technologies & Libraries

| Library       | Purpose                              |
|---------------|--------------------------------------|
| pandas        | Data loading, manipulation, saving   |
| re            | Regular expression cleaning          |
| html          | Unescape HTML entities               |
| nltk          | Tokenization, stopwords, lemmatizer  |
| textblob      | Simple polarity-based sentiment      |
| collections   | Word frequency counting              |

## 🔄 Preprocessing Steps (in order)

1. Handle missing values → replace with empty string
2. Unescape HTML entities (`&amp;` → `&`, etc.)
3. Lowercase everything
4. Remove Twitter mentions (`@username`)
5. Remove URLs (`http...`, `https...`, `www...`)
6. Remove emojis & non-ASCII characters
7. Remove punctuation
8. Normalize whitespace
9. Tokenize
10. Lemmatize words (using WordNet)
11. Remove English stopwords
12. Join tokens back into cleaned string

## 📊 What the Code Produces

- Console output:
  - DataFrame columns
  - Sample before/after cleaning
  - Top 20 most frequent words (after preprocessing)
  - First few rows with cleaned text + sentiment score + label
- File output:
  - `cleaned_data.csv` — original data + `cleaned_text`, `sentiment_score`, `sentiment_label`

**Sentiment labeling rules** (TextBlob polarity):

- > 0.0   → **Positive**
- < 0.0   → **Negative**
- = 0.0   → **Neutral**

(Note: thresholds are basic — many customer support tweets are neutral or slightly negative)

## 📁 Project Structure

module3-NLP-Text-Preprocessing/
├── data/
│   ├── cleaned_data.csv          # generated output
│   └── data.csv                  # input dataset (text column expected)
├── src/
│   └── preprocessing.py          # main script (cleaning + frequency + sentiment)
├── .gitignore
├── README.md
└── requirements.txt


## ▶️ How to Run

### 1. Clone or download the project
###cd into the project folder

### 2. (Strongly recommended) Create virtual environment
python -m venv venv
source venv/bin/activate          # Linux / macOS
### or
venv\Scripts\activate             # Windows

### 3. Install dependencies
pip install -r requirements.txt

### 4. Run the script (first run will download ~50–80 MB of NLTK data)
python src/preprocessing.py

## Important notes

First execution may take 1–3 minutes longer due to NLTK resource downloads (punkt_tab, wordnet, omw-1.4, stopwords)
Make sure data/data.csv exists and contains a column named text
Output file cleaned_data.csv will be created in the data/ folder


## 📈 Possible Next Steps / Improvements

- Visualize word cloud (using wordcloud library)
- Plot sentiment distribution (bar chart or pie)
- Use VADER instead of TextBlob (better for social media)
- Add bigram/trigram frequency analysis
- Filter only customer messages (if author_id or inbound column exists)
- Try transformer-based sentiment (Hugging Face pipeline("sentiment-analysis"))

## 📄 License
MIT License
Feel free to use, modify, and share for learning purposes.

Built as part of NLP learning journey – February 2026
