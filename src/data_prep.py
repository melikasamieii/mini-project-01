from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data/creditcard.csv'
FEATURES = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']


def prepare_data(path=DATA_PATH, verbose=True):
    # 1. Load and check the dataset
    df = pd.read_csv(path)
    if set(df.columns) != set(FEATURES + ['Class']):
        raise ValueError('Unexpected dataset columns')
    if not df['Class'].dropna().isin([0, 1]).all():
        raise ValueError('Class must be 0 or 1')

    # 2. Analyze the raw data
    if verbose:
        df.info()
    summary = (
        f'Raw samples: {len(df)}, features: {len(FEATURES)}\n\n'
        f'Missing values: {df.isna().sum().sum()}\n\n'
        f'Duplicate rows: {df.duplicated().sum()}\n\n'
        f'Raw class counts: {df.Class.value_counts().to_dict()}\n\n'
        + '```\n' + df.describe().to_string() + '\n```\n'
    )

    # 3. Remove duplicates and incomplete rows
    df = df.drop_duplicates().dropna()
    X = df[FEATURES]
    y = df['Class'].astype(int)
    summary += (f'\nClean samples: {len(df)}\n\n'
                f'Clean class counts: {y.value_counts().to_dict()}\n\n'
                f'Fraud percentage: {100 * y.mean():.4f}%\n')

    # 4. Stratified split; scaling is performed in train.py
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    summary += (f'\nTrain fraud percentage: {100 * y_train.mean():.4f}%\n\n'
                f'Test fraud percentage: {100 * y_test.mean():.4f}%\n')
    if verbose:
        print(summary)
    return X_train, X_test, y_train, y_test, summary


if __name__ == '__main__':
    prepare_data()
