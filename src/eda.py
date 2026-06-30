import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from collections import Counter
from pathlib import Path

# Absolute paths — works regardless of where script is run from
BASE_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = BASE_DIR / 'outputs' / 'figures'
MODELS_DIR  = BASE_DIR / 'outputs' / 'models'
DATA_PATH   = BASE_DIR / 'data' / 'cleaned_tweets.csv'

try:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
except FileExistsError:
    pass
def run_eda():
    print("Loading cleaned data...")
    df = pd.read_csv(DATA_PATH)

    # ── 1. Class Distribution ──────────────────────────────────────
    print("\n[1/4] Plotting class distribution...")
    plt.figure(figsize=(10, 5))
    order = df['cyberbullying_type'].value_counts().index
    sns.countplot(data=df, x='cyberbullying_type', order=order,
                  hue='cyberbullying_type', palette='Set2', legend=False)
    plt.title('Class Distribution of Cyberbullying Types', fontsize=14)
    plt.xlabel('Cyberbullying Type')
    plt.ylabel('Number of Tweets')
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'class_distribution.png', dpi=150)
    plt.close()
    print("    Saved: class_distribution.png")

    # ── 2. Tweet Length Distribution ───────────────────────────────
    print("\n[2/4] Plotting tweet length distribution...")
    df['text_length'] = df['clean_text'].apply(lambda x: len(str(x).split()))
    plt.figure(figsize=(12, 5))
    for label in df['cyberbullying_type'].unique():
        subset = df[df['cyberbullying_type'] == label]['text_length']
        sns.kdeplot(subset, label=label, fill=False)
    plt.title('Tweet Length Distribution by Class', fontsize=13)
    plt.xlabel('Word Count')
    plt.ylabel('Density')
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'tweet_length_distribution.png', dpi=150)
    plt.close()
    print("    Saved: tweet_length_distribution.png")

    # ── 3. Top 20 Most Frequent Words ─────────────────────────────
    print("\n[3/4] Plotting top 20 words...")
    all_words = ' '.join(df['clean_text'].dropna()).split()
    word_freq = Counter(all_words).most_common(20)
    words, counts = zip(*word_freq)
    plt.figure(figsize=(12, 5))
    sns.barplot(x=list(words), y=list(counts), hue=list(words), palette='Blues_d', legend=False)
    plt.title('Top 20 Most Frequent Words (after preprocessing)', fontsize=13)
    plt.xlabel('Word')
    plt.ylabel('Frequency')
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'top20_words.png', dpi=150)
    plt.close()
    print("    Saved: top20_words.png")

    # ── 4. Average Tweet Length per Class ─────────────────────────
    print("\n[4/4] Plotting average tweet length per class...")
    avg_len = df.groupby('cyberbullying_type')['text_length'].mean().sort_values()
    plt.figure(figsize=(10, 5))
    avg_len.plot(kind='barh', color='steelblue')
    plt.title('Average Tweet Length per Class', fontsize=13)
    plt.xlabel('Average Word Count')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'avg_length_per_class.png', dpi=150)
    plt.close()
    print("    Saved: avg_length_per_class.png")

    # ── Summary ────────────────────────────────────────────────────
    print("\n── Summary Stats ──────────────────────────────")
    print(f"Total samples    : {len(df)}")
    print(f"Classes          : {df['cyberbullying_type'].nunique()}")
    print(f"Avg tweet length : {df['text_length'].mean():.1f} words")
    print(f"Max tweet length : {df['text_length'].max()} words")
    print(f"Min tweet length : {df['text_length'].min()} words")
    print("───────────────────────────────────────────────")
    print(f"\nAll figures saved to: {FIGURES_DIR}")

if __name__ == '__main__':
    run_eda()