import argparse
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
    except (TypeError, ValueError):
        return np.nan


def parse_bool(value):
    return 1 if str(value).strip().lower() == 'true' else 0


def load_records(data_path, max_rows):
    records, severities = [], []
    with data_path.open('r', encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            try:
                severity = int(row['Severity'])
                ts = row['Start_Time']
                hour, month = int(ts[11:13]), int(ts[5:7])
                weekday = datetime.fromisoformat(ts.replace('Z', '')).weekday()
            except (KeyError, TypeError, ValueError):
                continue
            record = {
                'is_severe': int(severity >= SEVERE_THRESHOLD), 'hour': hour,
                'month': month, 'weekday': weekday, 'is_weekend': int(weekday >= 5)
            }
            for col in NUMERIC_COLUMNS:
                record[col] = parse_float(row.get(col))
            for col in BOOL_COLUMNS:
                record[col] = parse_bool(row.get(col))
            record['Weather_Condition'] = row.get('Weather_Condition') or 'Unknown'
            for col in TWILIGHT_COLUMNS:
                record[col] = TWILIGHT_MAP.get(row.get(col) or 'Unknown', -1)
            records.append(record)
            severities.append(severity)
            if max_rows and len(records) >= max_rows:
                break
    if not records:
        raise ValueError('No usable rows found; check the CSV file and required columns.')
    df = pd.DataFrame(records)
    df['Weather_Condition'] = pd.factorize(df['Weather_Condition'])[0]
    df = df.fillna(df.median(numeric_only=True)).fillna(-1)
    return df, pd.Series(severities)


def main():
    parser = argparse.ArgumentParser(description='Explore crash severity using the Kaggle US Accidents CSV.')
    parser.add_argument('--input', type=Path, required=True, help='Path to US_Accidents_March23.csv')
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'))
    parser.add_argument('--max-rows', type=int, default=20000,
                        help='First N usable rows; use 0 to read all rows (default: 20000)')
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f'CSV file not found: {args.input}')
    if args.max_rows < 0:
        parser.error('--max-rows must be zero or a positive integer')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df, severity_series = load_records(args.input, args.max_rows)

    plt.figure(figsize=(6, 4))
    severity_series.value_counts().sort_index().plot(kind='bar', color='#4472c4')
    plt.xlabel('Original severity label (1-4)')
    plt.ylabel('Accident count')
    plt.title(f'Severity distribution (up to {len(df):,} rows)')
    plt.tight_layout()
    plt.savefig(args.output_dir / 'severity_distribution.png', dpi=300)
    plt.close()

    feature_cols = [c for c in df.columns if c != 'is_severe']
    X, y = df[feature_cols].to_numpy(dtype=np.float32), df['is_severe'].to_numpy()
    if len(np.unique(y)) < 2:
        parser.error('Selected rows contain only one target class; increase --max-rows.')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    model = HistGradientBoostingClassifier(learning_rate=0.07, max_depth=8, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    y_pred, y_proba = model.predict(X_test), model.predict_proba(X_test)[:, 1]
    print(f'Usable rows: {len(df):,}; severe threshold: Severity >= {SEVERE_THRESHOLD}')
    print(classification_report(y_test, y_pred, digits=3, zero_division=0))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Not Severe', 'Severe'], yticklabels=['Not Severe', 'Severe'])
    plt.xlabel('Predicted label')
    plt.ylabel('True label')
    plt.title('Accident Severity Confusion Matrix')
    plt.tight_layout()
    plt.savefig(args.output_dir / 'severity_confusion_matrix.png', dpi=300)
    plt.close()

    n = min(2000, len(X_test))
    idx = np.random.RandomState(RANDOM_STATE).choice(len(X_test), size=n, replace=False)
    result = permutation_importance(model, X_test[idx], y_test[idx], n_repeats=2,
                                   random_state=RANDOM_STATE, n_jobs=-1)
    top = pd.Series(result.importances_mean, index=feature_cols).sort_values(ascending=False).head(12)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=top.values, y=top.index, palette='viridis')
    plt.xlabel('Mean importance')
    plt.ylabel('Feature')
    plt.title('Top features by permutation importance')
    plt.tight_layout()
    plt.savefig(args.output_dir / 'severity_feature_importance.png', dpi=300)
    plt.close()

    errors = pd.DataFrame(X_test, columns=feature_cols)
    errors['actual'], errors['predicted'], errors['probability'] = y_test, y_pred, y_proba
    samples = (errors[errors.actual != errors.predicted]
               .assign(confidence=lambda d: (d.probability - 0.5).abs())
               .sort_values('confidence', ascending=False).head(5))
    samples.to_csv(args.output_dir / 'misclassified_samples.csv', index=False)
    tidy = ['Distance(mi)', 'Temperature(F)', 'Visibility(mi)', 'Precipitation(in)',
            'Weather_Condition', 'hour', 'month', 'weekday', 'actual', 'predicted', 'probability']
    samples[tidy].rename(columns={'Distance(mi)': 'distance_mi', 'Temperature(F)': 'temperature_f',
                                  'Visibility(mi)': 'visibility_mi', 'Precipitation(in)': 'precip_in'}
                         ).to_csv(args.output_dir / 'misclassified_table.csv', index=False)
    print(f'Charts and error tables saved in {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
