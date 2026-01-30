import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False


def load_and_prepare(path):
    df = pd.read_csv(path)
    # Clean column names
    df.columns = [c.strip() for c in df.columns]
    # Binary target: Status -> Dead=1, Alive=0
    df = df.dropna(subset=['Status'])
    df['target'] = (df['Status'].str.strip().str.lower() == 'dead').astype(int)

    # Drop columns that leak the answer or are identifiers
    drop_cols = ['Status', 'Survival Months']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns] + ['target'])
    y = df['target']
    return X, y


def build_preprocessor(X):
    # Simple heuristic: numeric columns are those with numeric dtypes
    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])
    return preprocessor


def evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0)
    }
    return metrics, classification_report(y_test, y_pred, zero_division=0), y_pred


def main(csv_path='Breast_Cancer.csv'):
    print('Cargando datos...')
    X, y = load_and_prepare(csv_path)
    preprocessor = build_preprocessor(X)

    X_processed = preprocessor.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )

    results = {}

    # Logistic Regression L2
    print('Entrenando LogisticRegression (L2)...')
    logreg_l2 = LogisticRegression(penalty='l2', C=1.0, solver='liblinear', max_iter=1000)
    metrics_l2, report_l2, ypred_l2 = evaluate_model(logreg_l2, X_train, X_test, y_train, y_test)
    results['logreg_l2'] = metrics_l2

    # Logistic Regression L1
    print('Entrenando LogisticRegression (L1)...')
    logreg_l1 = LogisticRegression(penalty='l1', C=1.0, solver='liblinear', max_iter=1000)
    metrics_l1, report_l1, ypred_l1 = evaluate_model(logreg_l1, X_train, X_test, y_train, y_test)
    results['logreg_l1'] = metrics_l1

    # Random Forest
    print('Entrenando RandomForest...')
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    metrics_rf, report_rf, ypred_rf = evaluate_model(rf, X_train, X_test, y_train, y_test)
    results['random_forest'] = metrics_rf

    # Gaussian Naive Bayes
    print('Entrenando GaussianNB...')
    gnb = GaussianNB()
    metrics_gnb, report_gnb, ypred_gnb = evaluate_model(gnb, X_train, X_test, y_train, y_test)
    results['gaussian_nb'] = metrics_gnb

    # XGBoost if available
    if HAS_XGB:
        print('Entrenando XGBoost...')
        xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
        metrics_xgb, report_xgb, ypred_xgb = evaluate_model(xgb, X_train, X_test, y_train, y_test)
        results['xgboost'] = metrics_xgb

    # Cross-validation (5-fold stratified)
    print('Validación cruzada (5-fold) para cada modelo...')
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Prepare models list
    models = {
        'logreg_l2': LogisticRegression(penalty='l2', C=1.0, solver='liblinear', max_iter=1000),
        'logreg_l1': LogisticRegression(penalty='l1', C=1.0, solver='liblinear', max_iter=1000),
        'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'gaussian_nb': GaussianNB()
    }
    if HAS_XGB:
        models['xgboost'] = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)

    cv_results = {}
    for name, model in models.items():
        print(f' CV para {name}...')
        scores = cross_val_score(model, X_processed, y, cv=skf, scoring='f1')
        cv_results[name] = {'f1_mean': float(np.mean(scores)), 'f1_std': float(np.std(scores))}

    # Effect of regularization C on logistic regression
    Cs = [0.01, 0.1, 1, 10, 100]
    reg_effect = {'L1': {}, 'L2': {}}
    for c in Cs:
        m_l2 = LogisticRegression(penalty='l2', C=c, solver='liblinear', max_iter=1000)
        scores_l2 = cross_val_score(m_l2, X_processed, y, cv=skf, scoring='f1')
        reg_effect['L2'][c] = float(np.mean(scores_l2))

        m_l1 = LogisticRegression(penalty='l1', C=c, solver='liblinear', max_iter=1000)
        scores_l1 = cross_val_score(m_l1, X_processed, y, cv=skf, scoring='f1')
        reg_effect['L1'][c] = float(np.mean(scores_l1))

    # Save results
    out_dir = 'results'
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(results).to_csv(os.path.join(out_dir, 'test_metrics.csv'))
    pd.DataFrame(cv_results).to_csv(os.path.join(out_dir, 'cv_metrics.csv'))
    pd.DataFrame(reg_effect).to_csv(os.path.join(out_dir, 'reg_effect.csv'))

    # Save classification reports and plots
    reports = {'logreg_l2': report_l2, 'logreg_l1': report_l1, 'random_forest': report_rf, 'gaussian_nb': report_gnb}
    if HAS_XGB:
        reports['xgboost'] = report_xgb
    for name, rep in reports.items():
        with open(os.path.join(out_dir, f'{name}_classification_report.txt'), 'w', encoding='utf-8') as f:
            f.write(rep)

    sns.set()
    # Confusion matrices
    preds = {}
    preds['logreg_l2'] = ypred_l2
    preds['logreg_l1'] = ypred_l1
    preds['random_forest'] = ypred_rf
    preds['gaussian_nb'] = ypred_gnb
    if HAS_XGB:
        preds['xgboost'] = ypred_xgb

    for name, y_pred in preds.items():
        cm = confusion_matrix(y_test, y_pred)
        plt.figure()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion matrix - {name}')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.savefig(os.path.join(out_dir, f'{name}_confusion_matrix.png'))
        plt.close()

    # ROC curves (if predict_proba available)
    plt.figure(figsize=(8,6))
    for name, model in models.items():
        try:
            probs = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, probs)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')
        except Exception:
            continue
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend()
    plt.savefig(os.path.join(out_dir, 'roc_curves.png'))
    plt.close()

    # Feature importances for tree models
    try:
        fi = rf.feature_importances_
        plt.figure(figsize=(6,4))
        plt.bar(range(len(fi)), fi)
        plt.title('RandomForest feature importances (index)')
        plt.savefig(os.path.join(out_dir, 'rf_feature_importances.png'))
        plt.close()
    except Exception:
        pass
    if HAS_XGB:
        try:
            fi_x = xgb.feature_importances_
            plt.figure(figsize=(6,4))
            plt.bar(range(len(fi_x)), fi_x)
            plt.title('XGBoost feature importances (index)')
            plt.savefig(os.path.join(out_dir, 'xgb_feature_importances.png'))
            plt.close()
        except Exception:
            pass

    # Print concise summary
    print('\n--- Test set metrics ---')
    for k, v in results.items():
        print(f'{k}: accuracy={v["accuracy"]:.3f}, precision={v["precision"]:.3f}, recall={v["recall"]:.3f}, f1={v["f1"]:.3f}')

    print('\n--- CV (f1 mean ± std) ---')
    for k, v in cv_results.items():
        print(f'{k}: {v["f1_mean"]:.3f} ± {v["f1_std"]:.3f}')

    print('\n--- Regularization effect (mean CV f1) ---')
    for pen in reg_effect:
        print(pen, reg_effect[pen])


if __name__ == '__main__':
    main()
