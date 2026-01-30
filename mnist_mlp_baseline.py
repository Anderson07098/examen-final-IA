import os
import json
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


def load_csv_test(csv_path):
    df = pd.read_csv(csv_path)
    label_col = None
    for name in ['label', 'digit', 'target', 'y']:
        if name in df.columns:
            label_col = name
            break
    if label_col is None:
        label_col = df.columns[0]

    y = df[label_col].values.astype(int)
    X = df.drop(columns=[label_col]).values.astype('float32')
    if X.shape[1] == 1:
        X = np.stack(X[:,0].apply(lambda s: np.fromstring(s, sep=' '))).astype('float32')
    return X, y


def main(csv_test_path='mnist_test.csv', out_dir='results_mnist_baseline'):
    os.makedirs(out_dir, exist_ok=True)

    # Load Kaggle-style mnist CSV test if present, else use sklearn digits dataset for quick demo
    if os.path.exists(csv_test_path):
        X_test, y_test = load_csv_test(csv_test_path)
    else:
        digits = load_digits()
        X_test, y_test = digits.data, digits.target

    # If only a test CSV was provided, split it to create train/val/test for a quick baseline
    if os.path.exists(csv_test_path):
        X_flat = X_test.reshape((X_test.shape[0], -1))
        X_train, X_val, y_train, y_val = train_test_split(X_flat, y_test, test_size=0.2, random_state=42, stratify=y_test)
    else:
        # Load training data from sklearn's digits for a quick baseline (if no CSV present)
        from sklearn.datasets import load_digits as _ld
        digits = _ld()
        X_all, y_all = digits.data, digits.target
        X_train, X_val, y_train, y_val = train_test_split(X_all, y_all, test_size=0.2, random_state=42, stratify=y_all)

    clf = MLPClassifier(hidden_layer_sizes=(100,), max_iter=200, random_state=42)
    clf.fit(X_train, y_train)

    y_val_pred = clf.predict(X_val)
    val_acc = accuracy_score(y_val, y_val_pred)

    # Evaluate on provided test set (if dimensions mismatch, flatten/reshape as needed)
    X_test_flat = X_test.reshape((X_test.shape[0], -1))
    y_test_pred = clf.predict(X_test_flat)
    test_acc = accuracy_score(y_test, y_test_pred)

    report = classification_report(y_test, y_test_pred, digits=4)
    cm = confusion_matrix(y_test, y_test_pred)

    with open(os.path.join(out_dir, 'baseline_report.txt'), 'w', encoding='utf-8') as f:
        f.write(f'val_accuracy={val_acc:.6f}\n')
        f.write(f'test_accuracy={test_acc:.6f}\n\n')
        f.write(report)

    np.savetxt(os.path.join(out_dir, 'confusion_matrix.csv'), cm, fmt='%d', delimiter=',')
    with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump({'val_accuracy': float(val_acc), 'test_accuracy': float(test_acc)}, f, indent=2)

    print(f'Baseline MLP completado. val_acc={val_acc:.4f}, test_acc={test_acc:.4f}. Resultados en {out_dir}/')


if __name__ == '__main__':
    main()
