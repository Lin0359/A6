# US Accident Severity: What Environmental Data Can Explain

An exploratory machine-learning project on whether weather, time, and road-context variables are enough to distinguish severe U.S. traffic crashes. The focus is model limitations and error analysis, not presenting a classifier as a safety decision system.

**Published write-up:** [What Makes a Traffic Accident Severe? A Data-Driven Look at the Limits of Environmental Prediction](https://medium.com/@hl6673510359/what-makes-a-traffic-accident-severe-a-data-driven-look-at-the-limits-of-environmental-prediction-44431202a643)  
**Dataset:** [US Accidents (2016–2023), Kaggle](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents)

## Project snapshot

The report describes a sample of 20,000 U.S. accident records and reframes the original 1–4 severity labels as binary: levels 3–4 are severe, and levels 1–2 are non-severe. Weather, road-feature indicators, twilight, and time features are used to explore classification performance. The report's main conclusion is that these environmental and context variables alone do not reliably identify severe crashes; important factors such as driver behavior, speed, and traffic density are absent.

The charts below are existing artifacts from the repository. They are historical outputs, not evidence that the current checked-in script reproduces the published model comparison.

## Existing visualizations

### Original severity distribution

![Distribution of original severity labels](severity_distribution.png)

### Binary model confusion matrix

![Confusion matrix from an earlier model run](severity_confusion_matrix.png)

### Permutation importance from an earlier model run

![Feature importance from an earlier model run](severity_feature_importance.png)

The report highlights missed severe crashes. For an imbalanced target, accuracy alone can hide this failure mode; severe-class recall, precision, F1, and a precision–recall curve should be reported alongside the confusion matrix. Feature importance is model- and sample-dependent and does not establish causal effects.

## Data and workflow

- **Source:** Kaggle's US Accidents dataset; this project does not call an API.
- **Target:** binary severity defined from the original severity labels using a threshold of 3.
- **Features in the current model script:** accident distance, weather measurements and condition, road indicators, time-derived variables, and twilight indicators.
- **Data handling:** the dataset itself is not stored here. Download it from Kaggle and follow Kaggle's terms before use or redistribution.
- **Current entry point:** [4mseverity_model.py[0m. It currently expects a local CSV path configured in the source and writes chart and error-analysis files to the working directory. Change [4mDATA_PATH[0m to the location of your downloaded [4mUS_Accidents_March23.csv[0m before running it.

Install the packages used by the current script:

```bash
python -m pip install pandas matplotlib numpy seaborn scikit-learn
python severity_model.py
```

## Reproducibility and interpretation notes

The repository's current code and the published report are not yet fully aligned:

1. The report describes Logistic Regression and Random Forest. The checked-in [4mseverity_model.py[0m currently fits a HistGradientBoostingClassifier. Existing plots and the saved misclassification table may come from a different run. Treat the figures as historical until the analysis is rerun and the code, metrics, and report are reconciled.
2. The script stops after the first 20,000 parseable rows. It does not randomly sample the full file, so results can depend on Kaggle's row ordering and may not match the report's sampling description.
3. It uses a stratified random train/test split, but does not hold out locations or time periods. Nearby or otherwise related records may appear in both sets, so this does not establish performance on new regions or future crashes.
4. The script reports a classification report and confusion matrix, but the workflow should also document the sample-selection rule, class counts, threshold, random seed, and severe-class recall/precision. It does not test calibration or statistical uncertainty.
5. Kaggle's severity field is a dataset label. It should not be described as a direct measure of injury severity without verifying the dataset's definition and reporting process. Associations and feature importance do not show that weather or road features cause crash severity.

These are the first items to resolve before using the outputs as decision evidence. The report itself discusses class imbalance, missing driver and traffic factors, and possible differences in reporting across areas.

## Files

| File | Purpose |
| --- | --- |
| `severity_model.py` | Current binary classification script and chart generation. |
| `severity_distribution.png` | Existing distribution of original severity labels. |
| `severity_confusion_matrix.png` | Existing confusion matrix from an earlier run. |
| `severity_feature_importance.png` | Existing permutation-importance plot from an earlier run. |
| `misclassified_table.csv` | Five saved example errors from an earlier run; not a representative error-rate estimate. |
| `final_project.py` | Separate voter-registration analysis that expects local Alabama workbooks; unrelated to the crash-severity pipeline and not runnable from this repository as-is. |

## References

- Lin Han, [published analysis](https://medium.com/@hl6673510359/what-makes-a-traffic-accident-severe-a-data-driven-look-at-the-limits-of-environmental-prediction-44431202a643).
- Sobhan Moosavi et al., [US Accidents dataset on Kaggle](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents).
