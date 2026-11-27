# U.S. Traffic Accident Severity

An exploratory machine-learning project on whether weather, road context, and time features can distinguish severe crashes in the U.S. The goal is to examine the limits of environmental prediction, not to build a tool for safety decisions.

**Published write-up:** [What Makes a Traffic Accident Severe? A Data-Driven Look at the Limits of Environmental Prediction](https://medium.com/@hl6673510359/what-makes-a-traffic-accident-severe-a-data-driven-look-at-the-limits-of-environmental-prediction-44431202a643)  
**Dataset:** [US Accidents (2016–2023), Kaggle](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents)

## Project snapshot

The original report describes a 20,000-row sample and groups dataset severity labels 1–2 as non-severe and 3–4 as severe. The model uses weather, road indicators, twilight, and time features. It does not include driver behavior, speed, or traffic density, and cannot support causal or operational conclusions.

The figures below are historical outputs from an earlier run. They are retained as part of the school project and are not claimed to have been regenerated from the current script.

## Existing visualizations

### Original severity distribution

![Historical distribution of original severity labels](severity_distribution.png)

### Confusion matrix

![Historical confusion matrix](severity_confusion_matrix.png)

### Permutation importance

![Historical permutation-importance chart](severity_feature_importance.png)

For an imbalanced target, accuracy can hide missed severe cases. Review severe-class precision, recall, and F1 with the confusion matrix. Importance scores depend on the model and sample; they do not establish causes.

## Data and workflow

- **Source:** Kaggle US Accidents dataset; this project does not call an API.
- **Input file:** download the dataset from Kaggle. The data is not included in this repository; follow Kaggle's terms.
- **Target:** Severity >= 3 is labeled severe.
- **Features:** weather, road indicators, distance, time-derived values, and twilight indicators.
- **Current model:** HistGradientBoostingClassifier, with a stratified random train/test split.
- **Default sample:** the first 20,000 usable rows in file order. This is not a random sample of the full dataset.

## Run locally

Use Python 3.10 or later. From the repository directory, install the listed dependencies:

~~~bash
python -m pip install -r requirements.txt
python severity_model.py --input path/to/US_Accidents_March23.csv
~~~

The script accepts an explicit input path, writes charts and error tables to outputs/, and prints a classification report. To set the sample size and output directory:

~~~bash
python severity_model.py --input path/to/US_Accidents_March23.csv --output-dir outputs --max-rows 20000
~~~

Set --max-rows 0 to read all usable rows. The full file is large and can require substantial memory and runtime. Generated files are ignored by Git.

## Reproducibility and interpretation notes

- The published report describes Logistic Regression and Random Forest; the current script uses HistGradientBoosting. The historical figures and sample error table may come from a different version, so they are not presented as current script results.
- The default sample follows file order and may overrepresent early rows. Results can change with the downloaded file version and row ordering.
- A stratified random split does not test performance in unseen regions or future time periods.
- The Kaggle Severity field is a dataset label. Confirm its definition before interpreting it as injury severity.
- Weather categories are encoded as integer codes in the existing implementation, a simplifying choice that can impose artificial ordering. Treat model scores and feature importance as exploratory.
- No fresh model results are reported here because the original data file is not available in the repository.

## Repository files

| File | Purpose |
| --- | --- |
| severity_model.py | Parameterized analysis script and chart generation |
| requirements.txt | Python dependencies |
| severity_distribution.png | Historical severity distribution |
| severity_confusion_matrix.png | Historical confusion matrix |
| severity_feature_importance.png | Historical feature-importance figure |
| misclassified_table.csv | Small historical example table, not an error-rate estimate |

## References

- Lin Han, [published analysis](https://medium.com/@hl6673510359/what-makes-a-traffic-accident-severe-a-data-driven-look-at-the-limits-of-environmental-prediction-44431202a643).
- Sobhan Moosavi et al., [US Accidents dataset](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents).
