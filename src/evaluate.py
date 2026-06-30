import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, f1_score, confusion_matrix,
    ConfusionMatrixDisplay, accuracy_score
)
from scipy.sparse import hstack
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_PATH   = BASE_DIR / 'data' / 'cleaned_tweets.csv'
MODELS_DIR  = BASE_DIR / 'outputs' / 'models'
FIGURES_DIR = BASE_DIR / 'outputs' / 'figures'
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ['age', 'ethnicity', 'gender', 'not_cyberbullying', 'other_cyberbullying', 'religion']


def evaluate():
    print("Loading data and rebuilding test split (same random_state as training)...")
    df = pd.read_csv(DATA_PATH)
    df.dropna(subset=['clean_text', 'label'], inplace=True)

    X = df['clean_text'].astype(str)
    y = df['label'].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Loading saved TF-IDF vectorizers...")
    tfidf_word = joblib.load(MODELS_DIR / 'tfidf_word.pkl')
    tfidf_char = joblib.load(MODELS_DIR / 'tfidf_char.pkl')

    X_test_word = tfidf_word.transform(X_test)
    X_test_char = tfidf_char.transform(X_test)
    X_test_tfidf = hstack([X_test_word, X_test_char]).tocsr()

    print("Loading trained models...")
    model_files = {
        'Logistic Regression (tuned)': 'Logistic_Regression_tuned.pkl',
        'Random Forest':               'Random_Forest.pkl',
        'Linear SVM':                  'Linear_SVM.pkl',
        'Multinomial NB':              'Multinomial_NB.pkl',
        'Gradient Boosting':           'Gradient_Boosting.pkl',
        'Stacking Ensemble':           'Stacking_Ensemble.pkl',
    }

    results = {}
    best_model_name = None
    best_f1 = -1
    best_preds = None

    for name, filename in model_files.items():
        filepath = MODELS_DIR / filename
        if not filepath.exists():
            print(f"  Skipping {name} — file not found: {filename}")
            continue
        model = joblib.load(filepath)
        preds = model.predict(X_test_tfidf)
        f1 = f1_score(y_test, preds, average='weighted')
        acc = accuracy_score(y_test, preds)
        results[name] = {'f1_weighted': f1, 'accuracy': acc}
        print(f"  {name:<30} F1: {f1:.4f}  Acc: {acc:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_preds = preds

    print(f"\nBest model: {best_model_name} (F1: {best_f1:.4f})")

    # ── Confusion matrix for best model ─────────────────────────────
    print("\nGenerating confusion matrix for best model...")
    cm = confusion_matrix(y_test, best_preds)
    fig, ax = plt.subplots(figsize=(9, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap='Blues', xticks_rotation=30, values_format='d')
    plt.title(f'Confusion Matrix — {best_model_name}', fontsize=13)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'confusion_matrix_best_model.png', dpi=150)
    plt.close()
    print("  Saved: confusion_matrix_best_model.png")

    # ── Normalized confusion matrix (shows % confusion clearly) ────
    cm_norm = confusion_matrix(y_test, best_preds, normalize='true')
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f'Normalized Confusion Matrix — {best_model_name}', fontsize=13)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'confusion_matrix_normalized.png', dpi=150)
    plt.close()
    print("  Saved: confusion_matrix_normalized.png")

    # ── Model comparison bar chart ──────────────────────────────────
    print("\nGenerating model comparison chart...")
    names = list(results.keys())
    f1s = [results[n]['f1_weighted'] for n in names]
    sorted_pairs = sorted(zip(names, f1s), key=lambda x: x[1])
    names_sorted, f1s_sorted = zip(*sorted_pairs)

    plt.figure(figsize=(10, 6))
    bars = plt.barh(names_sorted, f1s_sorted, color='steelblue')
    plt.xlabel('Weighted F1 Score')
    plt.title('Model Benchmark Comparison (Weighted F1)', fontsize=13)
    plt.xlim(0, 1)
    for bar, score in zip(bars, f1s_sorted):
        plt.text(score + 0.01, bar.get_y() + bar.get_height()/2, f'{score:.3f}', va='center')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'model_comparison.png', dpi=150)
    plt.close()
    print("  Saved: model_comparison.png")

    # ── Per-class F1 breakdown for best model ───────────────────────
    print("\nGenerating per-class F1 breakdown...")
    report_dict = classification_report(y_test, best_preds, target_names=CLASS_NAMES, output_dict=True)
    per_class_f1 = {cls: report_dict[cls]['f1-score'] for cls in CLASS_NAMES}

    plt.figure(figsize=(10, 5))
    classes = list(per_class_f1.keys())
    scores = list(per_class_f1.values())
    colors = ['#4C72B0' if s >= 0.75 else '#DD8452' for s in scores]
    bars = plt.bar(classes, scores, color=colors)
    plt.ylabel('F1 Score')
    plt.title(f'Per-Class F1 Score — {best_model_name}', fontsize=13)
    plt.xticks(rotation=20)
    plt.ylim(0, 1)
    for bar, score in zip(bars, scores):
        plt.text(bar.get_x() + bar.get_width()/2, score + 0.02, f'{score:.2f}', ha='center')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'per_class_f1.png', dpi=150)
    plt.close()
    print("  Saved: per_class_f1.png")

    # ── Save full results as JSON for README/reporting ─────────────
    summary = {
        'best_model': best_model_name,
        'best_f1_weighted': round(best_f1, 4),
        'all_results': {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in results.items()},
        'per_class_f1': {k: round(v, 4) for k, v in per_class_f1.items()},
        'test_set_size': len(y_test),
        'train_set_size': len(y_train),
    }
    with open(MODELS_DIR.parent / 'evaluation_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved evaluation_summary.json")

    print("\n" + "="*55)
    print("FINAL EVALUATION SUMMARY")
    print("="*55)
    print(f"Best Model: {best_model_name}")
    print(f"Weighted F1: {best_f1:.4f}")
    print(f"\nPer-class F1 scores:")
    for cls, score in per_class_f1.items():
        flag = "  <-- weaker class" if score < 0.7 else ""
        print(f"  {cls:<22} {score:.4f}{flag}")
    print("="*55)


if __name__ == '__main__':
    evaluate()