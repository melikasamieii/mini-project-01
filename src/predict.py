import json
import math
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# Example transaction from the project definition
EXAMPLE = {'Time': 406, 'V1': -1.359807, 'V2': -0.072781, 'V3': 2.536347, 'V4': 1.378155, 'V5': -0.338321, 'V6': 0.462388, 'V7': 0.239599, 'V8': 0.098698, 'V9': 0.363787, 'V10': 0.090794, 'V11': -0.5516, 'V12': -0.617801, 'V13': -0.99139, 'V14': -0.311169, 'V15': 1.468177, 'V16': -0.470401, 'V17': 0.207971, 'V18': 0.025791, 'V19': 0.403993, 'V20': 0.251412, 'V21': -0.018307, 'V22': 0.277838, 'V23': -0.110474, 'V24': 0.066928, 'V25': 0.128539, 'V26': -0.189115, 'V27': 0.133558, 'V28': -0.021053, 'Amount': 149.62}


def predict(transaction):
    # 1. Load the trained model and scaler
    saved = joblib.load(ROOT / 'models/model.pkl')
    scaler = joblib.load(ROOT / 'models/scaler.pkl')
    model = saved['model']
    features = saved['features']
    threshold = saved['threshold']

    # 2. Validate and prepare the input
    if not isinstance(transaction, dict) or set(transaction) != set(features):
        raise ValueError('Input must contain exactly the required features')

    for value in transaction.values():
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('All features must be finite numbers')

    X = pd.DataFrame([transaction], columns=features)
    if scaler != 'passthrough':
        X = scaler.transform(X)

    # 3. Predict using the selected threshold
    probability = float(model.predict_proba(X)[0, 1])
    class_id = int(probability >= threshold)

    return {
        'prediction': 'Fraud' if class_id == 1 else 'Legitimate',
        'class_id': class_id,
        'probability': probability,
        'threshold': threshold,
        'status': 'success',
    }


if __name__ == '__main__':
    try:
        if len(sys.argv) > 1:
            with open(sys.argv[1], encoding='utf-8') as file:
                transaction = json.load(file)
        elif not sys.stdin.isatty():
            transaction = json.load(sys.stdin)
        else:
            transaction = EXAMPLE
        result = predict(transaction)
    except (OSError, ValueError, TypeError, OverflowError) as error:
        result = {'status': 'error', 'error': str(error)}

    output = json.dumps(result, indent=2)
    print(output)
    sys.exit(0 if result['status'] == 'success' else 1)
