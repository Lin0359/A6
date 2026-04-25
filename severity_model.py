import csv
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

DATA_PATH = Path(r'C:\Users\hl667\Desktop\代码作业\414\A6\US_Accidents_March23.csv')
MAX_ROWS = 20000
RANDOM_STATE = 42
SEVERE_THRESHOLD = 3

NUMERIC_COLUMNS = [
    'Distance(mi)', 'Temperature(F)', 'Humidity(%)', 'Pressure(in)',
    'Visibility(mi)', 'Wind_Speed(mph)', 'Precipitation(in)'
]
BOOL_COLUMNS = [
    'Amenity', 'Bump', 'Crossing', 'Give_Way', 'Junction', 'No_Exit', 'Railway',
    'Roundabout', 'Station', 'Stop', 'Traffic_Calming', 'Traffic_Signal', 'Turning_Loop'
]
TWILIGHT_COLUMNS = [
    'Sunrise_Sunset', 'Civil_Twilight', 'Nautical_Twilight', 'Astronomical_Twilight'
]
TWILIGHT_MAP = {'Day': 0, 'Night': 1, 'Dawn': 2, 'Dusk': 3}

def parse_float(value):
    try:
        return float(value)
    except Exception:
        return np.nan

def parse_bool(value):
    return 1 if str(value).strip().lower() == 'true' else 0

def load_records():
    records = []
    severities = []
    with DATA_PATH.open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            severity = row['Severity']
            if not severity:
                continue
            severity_int = int(severity)
            severities.append(severity_int)
            try:
                ts = row['Start_Time']
                hour = int(ts[11:13])
                month = int(ts[5:7])
                weekday = datetime.fromisoformat(ts.replace('Z', '')).weekday()
            except Exception:
                severities.pop()
                continue
            record = {
                'is_severe': 1 if severity_int >= SEVERE_THRESHOLD else 0,
                'hour': hour,
                'month': month,
                'weekday': weekday,
                'is_weekend': 1 if weekday >= 5 else 0,
            }
            for col in NUMERIC_COLUMNS:
                record[col] = parse_float(row[col])
            for col in BOOL_COLUMNS:
                record[col] = parse_bool(row[col])
            record['Weather_Condition'] = row['Weather_Condition'] or 'Unknown'
            for col in TWILIGHT_COLUMNS:
                value = row[col] or 'Unknown'
                record[col] = TWILIGHT_MAP.get(value, -1)
            records.append(record)
            if len(records) >= MAX_ROWS:
                break
    df = pd.DataFrame(records)
    df['Weather_Condition'] = pd.factorize(df['Weather_Condition'])[0]
    df = df.fillna(df.median(numeric_only=True)).fillna(-1)
    severity_series = pd.Series(severities[: len(df)])
    return df, severity_series

def save_severity_distribution(severity_series):
    plt.figure(figsize=(6, 4))
    severity_series.value_counts().sort_index().plot(kind='bar', color='#4472c4')
    plt.xlabel('Original severity label (1-4)')
    plt.ylabel('Accident count')
    plt.title('Severity distribution (sample of 20k)')
    plt.tight_layout()
    plt.savefig('severity_distribution.png', dpi=300)
    plt.close()

def main():
    df, severity_series = load_records()
    save_severity_distribution(severity_series)
    feature_cols = [col for col in df.columns if col != 'is_severe']
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df['is_severe'].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )
    model = HistGradientBoostingClassifier(
        learning_rate=0.07,
        max_depth=8,
        random_state=RANDOM_STATE
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    print('Classification report:')
    print(classification_report(y_test, y_pred, digits=3))
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Not Severe', 'Severe'],
                yticklabels=['Not Severe', 'Severe'])
    plt.xlabel('Predicted label')
    plt.ylabel('True label')
    plt.title('Accident Severity Confusion Matrix')
    plt.tight_layout()
    plt.savefig('severity_confusion_matrix.png', dpi=300)
    plt.close()
    subset_size = min(2000, len(X_test))
    subset_idx = np.random.RandomState(RANDOM_STATE).choice(len(X_test), size=subset_size, replace=False)
    importance = permutation_importance(
        model,
        X_test[subset_idx],
        y_test[subset_idx],
        n_repeats=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    top_importance = pd.Series(importance.importances_mean, index=feature_cols).sort_values(ascending=False).head(12)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=top_importance.values, y=top_importance.index, palette='viridis')
    plt.xlabel('Mean importance')
    plt.ylabel('Feature')
    plt.title('Top drivers of severe accident predictions')
    plt.tight_layout()
    plt.savefig('severity_feature_importance.png', dpi=300)
    plt.close()
    X_mis = pd.DataFrame(X_test, columns=feature_cols)
    X_mis['actual'] = y_test
    X_mis['predicted'] = y_pred
    X_mis['probability'] = y_proba
    samples = (
        X_mis[X_mis['actual'] != X_mis['predicted']]
        .assign(confidence=lambda d: (d['probability'] - 0.5).abs())
        .sort_values(by='confidence', ascending=False)
        .head(5)
    )
    samples.to_csv('misclassified_samples.csv', index=False)
    tidy_cols = [
        'Distance(mi)', 'Temperature(F)', 'Visibility(mi)', 'Precipitation(in)',
        'Weather_Condition', 'hour', 'month', 'weekday', 'actual', 'predicted', 'probability'
    ]
    samples[tidy_cols].rename(columns={
        'Distance(mi)': 'distance_mi',
        'Temperature(F)': 'temperature_f',
        'Visibility(mi)': 'visibility_mi',
        'Precipitation(in)': 'precip_in'
    }).to_csv('misclassified_table.csv', index=False)
    print('\nRepresentative misclassified cases saved to misclassified_samples.csv and misclassified_table.csv')

if __name__ == '__main__':
    main()
