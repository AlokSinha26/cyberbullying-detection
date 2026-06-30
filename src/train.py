import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, f1_score
from imblearn.over_sampling import SMOTE
from scipy.sparse import hstack

BASE_DIR  = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / 'data' / 'cleaned_tweets.csv'
MODELS_DIR = BASE_DIR / 'outputs' / 'models'
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def train():
    print("Loading cleaned data...")
    df = pd.read_csv(DATA_PATH)
    df.dropna(subset=['clean_text', 'label'], inplace=True)

    X = df['clean_text'].astype(str)
    y = df['label'].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # ── TF-IDF: word n-grams + char n-grams ────────────────────────
    print("\nFitting word-level TF-IDF...")
    tfidf_word = TfidfVectorizer(max_features=100000, ngram_range=(1, 2), sublinear_tf=True)
    X_train_word = tfidf_word.fit_transform(X_train)
    X_test_word  = tfidf_word.transform(X_test)

    print("Fitting char-level TF-IDF...")
    tfidf_char = TfidfVectorizer(max_features=30000, ngram_range=(3, 5), analyzer='char_wb', sublinear_tf=True)
    X_train_char = tfidf_char.fit_transform(X_train)
    X_test_char  = tfidf_char.transform(X_test)

    X_train_tfidf = hstack([X_train_word, X_train_char]).tocsr()
    X_test_tfidf  = hstack([X_test_word, X_test_char]).tocsr()
    print(f"Combined TF-IDF matrix shape: {X_train_tfidf.shape}")

    # ── SMOTE ──────────────────────────────────────────────────────
    print("\nApplying SMOTE...")
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_sm, y_train_sm = smote.fit_resample(X_train_tfidf, y_train)
    print(f"After SMOTE — train samples: {X_train_sm.shape[0]}")

    # ── Hyperparameter tuning: Logistic Regression ─────────────────
    print("\nTuning Logistic Regression (GridSearchCV, this takes a few minutes)...")
    param_grid = {'C': [1, 5, 10], 'solver': ['liblinear', 'lbfgs']}
    base_lr = LogisticRegression(max_iter=2000, random_state=42)
    grid = GridSearchCV(base_lr, param_grid, cv=3, scoring='f1_weighted', n_jobs=-1, verbose=1)
    grid.fit(X_train_sm, y_train_sm)
    print(f"Best params: {grid.best_params_}")
    best_lr = grid.best_estimator_

    models = {
        'Logistic Regression (tuned)': best_lr,
        'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=50, random_state=42, n_jobs=-1),
        'Linear SVM':          LinearSVC(max_iter=3000, random_state=42, C=1.0),
        'Multinomial NB':      MultinomialNB(),
        'Gradient Boosting':   GradientBoostingClassifier(n_estimators=150, max_depth=4, random_state=42),
    }

    results = {}
    print("\n" + "="*55)
    for name, model in models.items():
        print(f"\nTraining: {name} ...")
        model.fit(X_train_sm, y_train_sm)
        preds = model.predict(X_test_tfidf)
        f1 = f1_score(y_test, preds, average='weighted')
        results[name] = f1
        print(f"  Weighted F1: {f1:.4f}")
        print(classification_report(y_test, preds, digits=3))
        joblib.dump(model, MODELS_DIR / f"{name.replace(' ', '_').replace('(', '').replace(')', '')}.pkl")

    # ── Stacking Ensemble (LR + RF base, LR meta-learner) ──────────
    print("\n" + "="*55)
    print("\nTraining Stacking Ensemble...")
    stack = StackingClassifier(
        estimators=[
            ('lr', LogisticRegression(max_iter=1000, C=grid.best_params_['C'], random_state=42)),
            ('rf', RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)),
            ('svm', LinearSVC(max_iter=2000, random_state=42))
        ],
        final_estimator=LogisticRegression(max_iter=1000, random_state=42),
        n_jobs=-1
    )
    stack.fit(X_train_sm, y_train_sm)
    stack_preds = stack.predict(X_test_tfidf)
    stack_f1 = f1_score(y_test, stack_preds, average='weighted')
    results['Stacking Ensemble'] = stack_f1
    print(f"  Stacking Ensemble Weighted F1: {stack_f1:.4f}")
    print(classification_report(y_test, stack_preds, digits=3))

    joblib.dump(stack, MODELS_DIR / 'Stacking_Ensemble.pkl')
    joblib.dump(tfidf_word, MODELS_DIR / 'tfidf_word.pkl')
    joblib.dump(tfidf_char, MODELS_DIR / 'tfidf_char.pkl')

    print("\n" + "="*55)
    print("BENCHMARK RESULTS (Weighted F1)")
    print("="*55)
    for name, score in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"  {name:<30} {score:.4f}")
    print("="*55)

if __name__ == '__main__':
    train()