# BAKERY-Spectra-Classification

## Project Overview
This project classifies bakery products and their storage conditions from impedance spectroscopy data, using frequency-domain measurements and several supervised machine learning methods.

Course project, University of Trento (AI for Food Quality Control), 2024. Authors: [names of all team members].

## Dataset Description

### Measurement Characteristics
- **Technology**: Impedancemetry with a Vector Network Analyzer
- **Acquisition range**: 300 to 900 MHz
- **Features**: 202 per sample (101 gain values and 101 phase values)

### Sample Details
- **Bakery products** (2): Bread (A), Cookies (B)
- **Storage conditions** (3): Open (1), Wrapped (2), Humid environment (3)
- **Replicates**: 10 per combination
- **Original sample count**: 60

### Data Augmentation
To address the small dataset, Gaussian noise was added to the gain features of the original samples, at two noise levels:
- First augmentation: slight noise
- Second augmentation: higher noise
- Final dataset: 180 samples (60 original and 120 augmented)

## Classification Tasks

**Product type** (2 classes), without and with the storage condition as an input feature.

**Storage condition** (3 classes), without and with the product type as an input feature.

## Algorithms
Five supervised classifiers are compared in the main analysis: Support Vector Machine (SVM), K-Nearest Neighbors (KNN), Random Forest, Neural Network (scikit-learn MLP) and Logistic Regression. Linear Discriminant Analysis (LDA) is analysed separately in the LDA notebooks.

## Project Structure
```
BAKERY-Spectra-Classification/
├── hyperparameter_tuning/            # Hyperparameter tuning code and results
├── results/                          # Classification results
├── RawData/                          # Original dataset
├── preprocessing.ipynb               # Data preprocessing and augmentation
├── processed_bakery_data.csv         # Preprocessed dataset
├── augmented_bakery_data.csv         # Augmented dataset (180 samples)
├── Product_Type_Classification.ipynb # Product type classification
├── Storage_Condition_Classification.ipynb # Storage condition classification
├── LDA_Product_Classification.ipynb  # LDA, product type
├── LDA_Storage_Classification.ipynb  # LDA, storage condition
├── analysis_summary.txt              # Summary of the storage condition analysis
├── Product_type_analysis_summary.txt # Summary of the product type analysis
└── README.md
```

## Methodology

### Data Preprocessing
1. Load the raw impedance measurements.
2. Extract the gain and phase features.
3. Augment the data with Gaussian noise (60 to 180 samples).
4. Standardise the features (standard scaling).

### Hyperparameter Tuning
Grid search with cross-validation for each classifier. The best parameters are stored in a JSON file and reused in the classification notebooks.

### Evaluation
Stratified 10-fold cross-validation (shuffled, seed 42). Reported metrics are accuracy (mean and standard deviation over the folds), confusion matrices, classification reports, macro one-vs-rest ROC AUC, and paired t-tests for the effect of adding the other label as a feature. Random Forest feature importances are computed for the storage condition task.

## Results

Accuracy is the mean ± standard deviation over the 10 folds.

**Evaluation protocol and its limits.** The folds are drawn from all 180 rows of the augmented dataset, and the features were standardised on the full dataset. A noisy copy of a measurement is not kept in the same fold as its original, so a test fold can contain augmented copies of samples that are in the training folds. The accuracies below are therefore optimistic. A grouped evaluation (all copies of a measurement in the same fold, scaling and hyperparameters fitted on the training folds only, testing on original measurements) is the planned correction.

### Storage condition classification (3 classes)

| Model | Without product type | With product type |
|---|---|---|
| SVM | 0.9278 ± 0.0434 | 0.9389 ± 0.0389 |
| Random Forest | **0.9611 ± 0.0500** | **0.9667 ± 0.0369** |
| KNN | 0.9167 ± 0.0714 | 0.9167 ± 0.0714 |
| Neural Network | 0.8500 ± 0.0898 | 0.8611 ± 0.0833 |
| Logistic Regression | 0.8444 ± 0.0648 | 0.8611 ± 0.0669 |

### Product type classification (2 classes)

| Model | Without storage condition | With storage condition |
|---|---|---|
| SVM | 0.9833 ± 0.0255 | 0.9889 ± 0.0222 |
| Random Forest | 0.9889 ± 0.0222 | 0.9889 ± 0.0222 |
| KNN | 0.9889 ± 0.0222 | **0.9944 ± 0.0167** |
| Neural Network | 0.9778 ± 0.0272 | 0.9833 ± 0.0255 |
| Logistic Regression | 0.9833 ± 0.0255 | 0.9778 ± 0.0369 |

### Findings
Random Forest gave the best storage condition accuracy (96.7% with the product type), but its lead over SVM (2.8 points) is smaller than the fold-to-fold standard deviation, so the ranking of the top methods is not clear. Adding the other label as a feature did not significantly improve any model in either task (all p-values 0.34 or higher; the folds overlap, so the p-values are indicative only). Product type is easy to classify: every model reaches at least 97.8%. The dataset has only 60 independent measurements, so all results should be read with caution.

## Requirements
Python 3, scikit-learn, pandas, NumPy, SciPy, Matplotlib, seaborn, Jupyter Notebook.

## How to Run
1. Clone the repository and install the requirements.
2. Run `preprocessing.ipynb` to prepare and augment the data.
3. Run the hyperparameter tuning notebooks in `hyperparameter_tuning/`.
4. Run the classification notebooks for each task.
5. Review the results in `results/`.
