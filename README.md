			Disease Prediction Using Machine Learning

Project Overview

This project develops a machine learning-based classification system to predict whether a breast tumour is benign or malignant using the Breast Cancer Wisconsin (Diagnostic) dataset. The dataset is loaded through Scikit-learn and was originally obtained from the UCI Machine Learning Repository. The workflow is divided into three main phases: data preprocessing, model implementation, and model evaluation. Four machine learning classifiers are trained and compared using a stratified train/test split and 5-fold stratified cross-validation.

 Objectives

	Load and explore the Breast Cancer Wisconsin (Diagnostic) dataset.
	Check data quality, missing values, duplicate rows, and outliers.
	Analyse class distribution and feature relationships.
	Train and tune four machine learning classification models.
	Compare model performance using standard classification metrics.
	Evaluate model performance using confusion matrices, ROC curves, and precision-recall curves.
	Identify important features using permutation importance.

 Dataset and Experimental Setup

Parameter	Configuration
Dataset	Breast Cancer Wisconsin (Diagnostic)
Data source	Scikit-learn (originally UCI)
Total samples	569
Input features	30 numeric features
Classes	2 (Benign and Malignant)
Positive class	Malignant (1)
Training set	80%
Test set	20%
Data split	Stratified train/test split
Cross-validation	5-fold StratifiedKFold
Model selection metric	F1-score
Random seed	42
 					Methodology

1. Data Preprocessing

The Breast Cancer Wisconsin dataset is loaded using `load_breast_cancer()` from Scikit-learn. The original target labels are changed so that malignant is represented by `1` and benign by `0`. This makes precision and recall directly describe malignant tumour detection.

2. Exploratory Data Analysis

The project visualises the class distribution, correlation between mean features, and distributions of the four features most strongly correlated with the target. These plots help understand the dataset before model training.

3. Model Implementation

Four classifiers are trained and tuned:

	Logistic Regression
	Random Forest
	Support Vector Machine (SVM with RBF kernel)
	K-Nearest Neighbours (KNN)

GridSearchCV with 5-fold stratified cross-validation is used to tune the model parameters. F1-score is used as the optimisation metric. StandardScaler is included in the pipelines for Logistic Regression, SVM, and KNN. Random Forest is trained without feature scaling.

4. Model Evaluation

The selected models are evaluated on the held-out test set. The notebook calculates the following metrics:

	Accuracy
	Precision
	Recall (Sensitivity)
	Specificity
	F1-score
	ROC-AUC
	PR-AUC (Average Precision)
	Matthews Correlation Coefficient (MCC)
	False Negatives (FN) and False Positives (FP)

The best model is selected based on cross-validation F1-score, not on the test-set score. This keeps the test set as an independent evaluation set.

 ## Results

### Class Distribution
![Class Distribution](./results/class_distribution.png)

### Confusion Matrices
![Confusion Matrices](./results/confusion_matrices.png)

### Correlation Heatmap
![Correlation Heatmap](./results/correlation_heatmap.png)

### Metric Comparison
![Metric Comparison](./results/metric_comparison.png)

### ROC and PR Curves
![ROC and PR Curves](./results/roc_pr_curves.png)

### Feature Importance
![Feature Importance](./results/feature_importance.png)

### Top Feature Distributions
![Top Feature Distributions](./results/top_feature_distributions.png)

 

Classification Metrics

The notebook saves the test-set performance metrics for all four classifiers in `results/metrics.csv`. The CSV file includes cross-validation F1, Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, PR-AUC, MCC, FN, and FP. The exact values are generated when the notebook is executed.

 Main Libraries

	NumPy
	Pandas
	Matplotlib
	Seaborn
	Scikit-learn

 Limitations

	The dataset contains 569 samples, and the test set contains only 114 samples; therefore, a single prediction error can noticeably affect the reported accuracy.
	The models are not externally validated using data from another hospital.
	Several features are strongly correlated, which may affect the interpretation of individual permutation importance values.
	This is an academic machine learning project and is not intended to be used as a medical diagnostic tool.

 Conclusion

This project demonstrates how machine learning algorithms can be used to classify breast tumour samples as benign or malignant. Four classifiers are tuned and compared using cross-validation and an independent test set. Multiple evaluation metrics and visualisations are used to assess their performance, while permutation importance is used to examine influential features. The results should be interpreted within the limitations of the dataset and the academic scope of this project.

Prepared by: Ashikur Rahman  
Program: MSc in ICT, KUET

