import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


def load_and_prepare(path='Cars.csv'):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    # Crear campo de texto combinando columnas descriptivas
    text_cols = ['Brand', 'Model', 'Engine_Type', 'Transmission', 'Color']
    for c in text_cols:
        if c not in df.columns:
            raise ValueError(f'Missing column: {c}')
    df['text'] = df[text_cols].astype(str).agg(' '.join, axis=1)
    # Target multiclass: Status
    df = df.dropna(subset=['Status'])
    y = df['Status'].astype(str).str.strip()
    X = df['text']
    return X, y, df


def train_and_evaluate(X, y, out_dir='results_cars'):
    os.makedirs(out_dir, exist_ok=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1,2), max_df=0.9)),
        ('clf', MultinomialNB(alpha=1.0))
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    # Metrics
    report = classification_report(y_test, y_pred, digits=4)
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision_macro': precision_score(y_test, y_pred, average='macro', zero_division=0),
        'recall_macro': recall_score(y_test, y_pred, average='macro', zero_division=0),
        'f1_macro': f1_score(y_test, y_pred, average='macro', zero_division=0)
    }

    # Save report and metrics
    with open(os.path.join(out_dir, 'classification_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report)
    pd = pd = None
    import json
    with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=pipeline.classes_)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=pipeline.classes_, yticklabels=pipeline.classes_)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix - MultinomialNB (TF-IDF)')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'confusion_matrix.png'))
    plt.close()

    # Cross-validation (5-fold) on whole data (f1_macro)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X, y, cv=skf, scoring='f1_macro')
    cv_summary = {'f1_macro_mean': float(np.mean(cv_scores)), 'f1_macro_std': float(np.std(cv_scores))}
    with open(os.path.join(out_dir, 'cv_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(cv_summary, f, indent=2)

    print('Metrics:', metrics)
    print('\nClassification report:\n', report)
    print('\nCV f1_macro:', cv_summary)

    return pipeline, metrics, report, cv_summary


def main():
    X, y, df = load_and_prepare('Cars.csv')
    train_and_evaluate(X, y, out_dir='results_cars')


if __name__ == '__main__':
    main()
