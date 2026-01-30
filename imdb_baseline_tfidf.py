import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


def load_imdb_csv(path='imdb_top_1000.csv'):
    df = pd.read_csv(path)
    # Try to detect text and label columns
    text_col = None
    label_col = None
    cols_low = [c.lower() for c in df.columns]
    # Prefer Overview/overview for text
    for c in df.columns:
        if 'overview' in c.lower() or 'review' in c.lower() or 'text' in c.lower():
            text_col = c
            break
    # Prefer IMDB_Rating or rating for label
    for c in df.columns:
        if 'imdb' in c.lower() and 'rating' in c.lower():
            label_col = c
            break
    if label_col is None:
        for c in df.columns:
            if 'rating' in c.lower() or 'score' in c.lower():
                label_col = c
                break

    # Fallbacks
    if text_col is None:
        for c in df.columns:
            if df[c].dtype == object:
                text_col = c
                break
    if label_col is None:
        # if no numeric rating, try a binary sentiment column
        for c in df.columns:
            if any(k in c.lower() for k in ['sentiment','label']):
                label_col = c
                break
    if label_col is None:
        # last resort: use second column
        label_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]

    df = df[[text_col, label_col]].dropna()
    X = df[text_col].astype(str).values
    y_raw = df[label_col].values

    # Map labels to binary 0/1
    if np.issubdtype(y_raw.dtype, np.number):
        vals = y_raw.astype(float)
        # If ratings are all high (like top-1000 movies), use median as threshold
        if vals.min() >= 7.0:
            thr = float(np.median(vals))
        else:
            thr = 7.0
        y = np.where(vals >= thr, 1, 0)
    else:
        y = np.array([1 if str(v).lower() in ('positive','pos','1','p','true','t') else 0 for v in y_raw])
    return X, y


def main(csv_path='imdb_top_1000.csv', out_dir='results_imdb', test_size=0.2, random_state=42):
    os.makedirs(out_dir, exist_ok=True)
    X, y = load_imdb_csv(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    vect = TfidfVectorizer(max_features=20000, ngram_range=(1,2), stop_words='english')
    Xtr = vect.fit_transform(X_train)
    Xte = vect.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(Xtr, y_train)

    y_pred = clf.predict(Xte)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    with open(os.path.join(out_dir, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write(f'accuracy={acc:.6f}\n\n')
        f.write(report)

    np.savetxt(os.path.join(out_dir, 'confusion_matrix.csv'), cm, fmt='%d', delimiter=',')
    # Save vectorizer and model using joblib
    try:
        import joblib
        joblib.dump(vect, os.path.join(out_dir, 'tfidf_vectorizer.joblib'))
        joblib.dump(clf, os.path.join(out_dir, 'logreg_model.joblib'))
    except Exception:
        pass

    metrics = {'accuracy': float(acc)}
    with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    print(f'Baseline TF-IDF entrenado. accuracy={acc:.4f}. Resultados en {out_dir}/')


if __name__ == '__main__':
    main()
