import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download required NLTK data (only needed first time)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [
        lemmatizer.lemmatize(token)
        for token in tokens
        if token not in stop_words and len(token) > 2
    ]
    return ' '.join(tokens)


def load_and_preprocess(filepath='data/cyberbullying_tweets.csv'):
    print(f"Loading data from {filepath} ...")
    df = pd.read_csv(filepath)
    print(f"Raw shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nClass distribution (raw):\n{df['cyberbullying_type'].value_counts()}\n")
    df.dropna(subset=['tweet_text', 'cyberbullying_type'], inplace=True)
    print("Cleaning text (this may take ~30 seconds) ...")
    df['clean_text'] = df['tweet_text'].apply(clean_text)
    df = df[df['clean_text'].str.strip() != '']
    label_map = {label: idx for idx, label in enumerate(sorted(df['cyberbullying_type'].unique()))}
    df['label'] = df['cyberbullying_type'].map(label_map)
    print(f"Clean shape: {df.shape}")
    print(f"\nLabel encoding: {label_map}\n")
    return df, label_map


if __name__ == '__main__':
    df, label_map = load_and_preprocess()
    df.to_csv('data/cleaned_tweets.csv', index=False)
    print("Saved cleaned data to data/cleaned_tweets.csv")
    print(df[['tweet_text', 'clean_text', 'cyberbullying_type', 'label']].head(5).to_string())