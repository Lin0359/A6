# US Accident Severity: What Environmental Data Can Explain

An exploratory machine-learning project on whether weather, time, and road-context variables can distinguish severe U.S. traffic crashes. The focus is model limitations and error analysis, not using a classifier for safety decisions.

**Published write-up:** [What Makes a Traffic Accident Severe? A Data-Driven Look at the Limits of Environmental Prediction](https://medium.com/@hl6673510359/what-makes-a-traffic-accident-severe-a-data-driven-look-at-the-limits-of-environmental-prediction-44431202a643)  
**Dataset:** [US Accidents (2016–2023), Kaggle](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents)

## Project snapshot

The report describes a sample of 20,000 crash records and converts severity labels 1–4 into a binary outcome: 3–4 are severe and 1–2 are non-severe. Weather, road indicators, twilight, and time features are used to explore classification. The analysis suggests these features alone do not reliably identify severe crashes; driver behavior, speed, and traffic density are not included.

The charts below are existing artifacts from an earlier run. They are not evidence that the current script reproduces the published model comparison.

## Existing visualizations

### Original severity distribution
![Distribution of original severity labels](severity_distribution.png)

### Binary model confusion matrix
![Confusion matrix from an earlier model run](severity_confusion_matrix.png)

### Permutation importance
![Feature importance from an earlier model run](severity_feature_importance.png)

For an imbalanced target, accuracy can hide missed severe crashes. Report severe-class recall, precision, F1, and a precision–recall curve alongside the confusion matrix. Feature importance is model- and sample-dependent and does not establish causal effects.

## Data and workflow

- **Source:** Kaggle US Accidents dataset; this project does not call an API.
- **Target:** binary severity threshold of 3.
- **Features:** accident distance, weather, road indicators, time-derived variables, and twilight indicators.
- **Data handling:** the dataset is not included. Download it from Kaggle and follow its terms.
- **Entry point:** [4mseverity_model.py[0m. It currently uses a local CSV path configured in the source and writes outputs to the working directory. Set [4mDATA_PATH[0m to your copy of [4mUS_Accidents_March23.csv[0m before running.

Install dependencies with [4mpython -m pip install pandas matplotlib numpy seaborn scikit-learn[0m and run [4mpython severity_model.py[0m.

## Reproducibility and interpretation notes

The code and published report are not fully aligned:

1. The report describes Logistic Regression and Random Forest, but the checked-in [4mseverity_model.py[0m fits a HistGradientBoostingClassifier. Existing plots and the saved error table may come from a different run. Treat them as historical until the code and report are reconciled.
2. The script takes the first 20,000 parseable rows rather than randomly sampling the full file, so results may depend on row ordering.
3. It uses a stratified random train/test split without holding out regions or time periods, so it does not establish performance in new locations or future crashes.
4. Document sample selection, class counts, threshold, random seed, severe-class recall and precision. Calibration and statistical uncertainty are not assessed.
5. Kaggle's severity is a dataset label; verify its definition before describing it as injury severity. Associations and feature importance do not establish causes.

## Files

| File | Purpose |
| --- | --- |
| [4mseverity_model.py[0m | Current binary classification and chart-generation script. |
| [4mseverity_distribution.png[0m | Existing original-label distribution. |
| [4mseverity_confusion_matrix.png[0m | Confusion matrix from an earlier run. |
| [4mseverity_feature_importance.png[0m | Permutation-importance plot from an earlier run. |
| [4mmisclassified_table.csv[0m | Five examples from an earlier run; not a representative error-rate estimate. |

## References

- Lin Han, [published analysis](https://medium.com/@hl6673510359/what-makes-a-traffic-accident-severe-a-data-driven-look-at-the-limits-of-environmental-prediction-44431202a643).
- Sobhan Moosavi et al., [US Accidents dataset on Kaggle](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents).
