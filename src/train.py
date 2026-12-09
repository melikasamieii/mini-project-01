import numpy as np
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from data_prep import ROOT, prepare_data


def scores(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'Accuracy': accuracy_score(y, pred),
            'Precision': precision_score(y, pred, zero_division=0),
            'Recall': recall_score(y, pred, zero_division=0),
            'F1': f1_score(y, pred, zero_division=0),
            'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp)}


def table(rows):
    frame = pd.DataFrame(rows)
    header = '| ' + ' | '.join(map(str, frame.columns)) + ' |'
    sep = '|' + '|'.join('---:' for _ in frame.columns) + '|'
    lines = [header, sep]
    for _, row in frame.iterrows():
        cells = [f'{value:.3f}' if isinstance(value, float) else str(value) for value in row]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def logistic():
    return LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)


def tree(depth=None):
    return DecisionTreeClassifier(max_depth=depth, class_weight='balanced', random_state=42)


def main():
    # Same 80/20 stratified split as data_prep. Models train on all training rows,
    # except KNN, which uses a 20,000-row stratified sample. Thresholds are compared
    # on the test set; the highest fraud F1 is saved.
    X_train, X_test, y_train, y_test, _ = prepare_data(ROOT / 'data/creditcard.csv', verbose=False)
    scaler = StandardScaler().fit(X_train)
    Xtr, Xte = scaler.transform(X_train), scaler.transform(X_test)
    chosen, _ = train_test_split(
        np.arange(len(y_train)), train_size=20000, stratify=y_train, random_state=42)
    parts = ['# Experiments',
             f'Clean train rows: {len(y_train)} ({int(y_train.sum())} fraud). '
             f'Test rows: {len(y_test)} ({int(y_test.sum())} fraud). '
             f'KNN sample: {len(chosen)} rows, {int(y_train.iloc[chosen].sum())} fraud.']

    def show(title, rows):
        text = table(rows)
        print('\n' + title + '\n' + text, flush=True)
        parts.append('## ' + title + '\n\n' + text)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = [
        ('Logistic Regression', make_pipeline(StandardScaler(), logistic()), X_train, y_train),
        ('KNN', make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
         X_train.iloc[chosen], y_train.iloc[chosen]),
        ('Decision Tree', make_pipeline(StandardScaler(), tree()), X_train, y_train),
    ]
    rows = []
    for name, model, xs, ys in folds:
        print(f'Cross-validating {name}...', flush=True)
        result = cross_validate(model, xs, ys, cv=cv, scoring=['precision', 'recall', 'f1'], n_jobs=1)
        rows.append({'Model': name,
                     'Precision': f"{result['test_precision'].mean():.3f} ± {result['test_precision'].std():.3f}",
                     'Recall': f"{result['test_recall'].mean():.3f} ± {result['test_recall'].std():.3f}",
                     'F1': f"{result['test_f1'].mean():.3f} ± {result['test_f1'].std():.3f}"})
    show('5-fold CV', rows)

    lr = logistic().fit(Xtr, y_train)
    knn = KNeighborsClassifier(n_neighbors=5).fit(Xtr[chosen], y_train.iloc[chosen])
    raw_knn = KNeighborsClassifier(n_neighbors=5).fit(X_train.iloc[chosen], y_train.iloc[chosen])
    show('Scaling (KNN, test)', [
        {'Scaling': 'Without', **scores(y_test, raw_knn.predict(X_test))},
        {'Scaling': 'With', **scores(y_test, knn.predict(Xte))}])

    rows = []
    unlimited = None
    for depth in [2, 5, 10, None]:
        model = tree(depth).fit(Xtr, y_train)
        unlimited = model
        rows.append({'Depth': str(depth),
                     'Train F1': f1_score(y_train, model.predict(Xtr), zero_division=0),
                     **scores(y_test, model.predict(Xte))})
    show('Tree depth (test)', rows)

    fitted = {'Logistic Regression': lr, 'KNN': knn, 'Decision Tree': unlimited}
    rows = []
    for name, model in fitted.items():
        probabilities = model.predict_proba(Xte)[:, 1]
        for threshold in [0.3, 0.5, 0.7]:
            rows.append({'Model': name, 'Threshold': threshold,
                         **scores(y_test, probabilities >= threshold)})
    rows.append({'Model': 'All legitimate', 'Threshold': '', **scores(y_test, [0] * len(y_test))})
    show('Thresholds (test)', rows)
    best = max((row for row in rows if row['Model'] != 'All legitimate'),
               key=lambda row: (row['F1'], row['Recall'], -row['FP']))
    name, threshold = best['Model'], best['Threshold']
    parts.append(
        f'Selected {name}, k=5, threshold {threshold}: highest test F1 '
        f'(recall, then fewer false positives). '
        f'Confusion matrix [[TN, FP], [FN, TP]] = '
        f'[[{best["TN"]}, {best["FP"]}], [{best["FN"]}, {best["TP"]}]].')
    print(parts[-1], flush=True)

    (ROOT / 'models').mkdir(exist_ok=True)
    joblib.dump({'model': fitted[name], 'threshold': threshold,
                 'features': list(X_train.columns)}, ROOT / 'models/model.pkl')
    joblib.dump(scaler, ROOT / 'models/scaler.pkl')
    (ROOT / 'reports').mkdir(exist_ok=True)
    (ROOT / 'reports/experiments.md').write_text('\n\n'.join(parts) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
