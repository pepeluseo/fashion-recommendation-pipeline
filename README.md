# Fashion Recommendation Prediction Pipeline

## Project Description

This project builds an end-to-end machine learning pipeline to predict whether a customer would recommend a fashion product based on structured review information and free-text review content.

The business scenario is based on StyleSense, an online women's clothing retailer. As the number of customer reviews grows, some reviews may contain useful text feedback but may not include a recommendation label. The goal of this project is to use existing labeled reviews to train a model that can predict whether a customer would recommend a product.

The dataset includes numerical, categorical, and text features. The final solution uses a scikit-learn pipeline to combine preprocessing, natural language processing, model training, hyperparameter tuning, evaluation, model saving, and inference.

## Getting Started

These instructions explain how to run the project in a Jupyter Notebook environment, such as the Udacity Workspace.

### Dependencies

The project uses the following Python libraries:

```python
numpy
pandas
matplotlib
scikit-learn
spacy
joblib
```

The main machine learning components used are:

```python
train_test_split
Pipeline
ColumnTransformer
SimpleImputer
StandardScaler
OneHotEncoder
FunctionTransformer
TfidfVectorizer
LogisticRegression
GridSearchCV
classification_report
confusion_matrix
ConfusionMatrixDisplay
```

### Installation

If the required packages are not already available in the environment, install them using:

```bash
pip install numpy pandas matplotlib scikit-learn spacy joblib
```

In the Udacity Workspace, most dependencies are usually preinstalled. If `spacy` is not available, install it with:

```bash
pip install spacy
```

## Project Structure

The project contains the following main files:

```text
.
├── data/
│   └── reviews.csv
├── screenshot/
│   └── Baseline_vs_Tuned_Model_Performance.png
|   └── GridSearchCV.png
|   └── Tuned_Logistic_Regression_Pipeline.png
|   └── Numerical_Feature_Distributions.png
├── starter.ipynb
├── fashion_recommendation_pipeline.pkl
└── README.md
```

### File Descriptions

- `starter.ipynb`: Main notebook containing data exploration, preprocessing, pipeline construction, training, hyperparameter tuning, evaluation, model saving, and inference.
- `data/reviews.csv`: Dataset containing customer reviews and product information.
- `fashion_recommendation_pipeline.pkl`: Saved trained machine learning pipeline.
- `README.md`: Project documentation.

## Dataset

The dataset contains customer reviews for fashion products. The target column is:

- `Recommended IND`: Binary target variable where `1` means the customer recommends the product and `0` means the customer does not recommend the product.

The feature columns include:

- `Clothing ID`: Product identifier treated as a categorical variable.
- `Age`: Age of the reviewer.
- `Title`: Review title.
- `Review Text`: Main review text.
- `Positive Feedback Count`: Number of positive feedback votes received by the review.
- `Division Name`: Product division.
- `Department Name`: Product department.
- `Class Name`: Product class.

## Project Instructions

The project follows these main steps:

1. Load the review dataset.
2. Explore the dataset structure, target distribution, missing values, and feature types.
3. Separate features and target variable.
4. Split the data into training and testing sets.
5. Build preprocessing pipelines for numerical, categorical, and text features.
6. Combine preprocessing steps using `ColumnTransformer`.
7. Build a complete scikit-learn pipeline with preprocessing and Logistic Regression.
8. Train the baseline model.
9. Evaluate the baseline model using accuracy, precision, recall, F1-score, classification report, and confusion matrix.
10. Use `GridSearchCV` for hyperparameter tuning.
11. Evaluate the tuned model on the test set.
12. Compare baseline and tuned model performance.
13. Save the final trained pipeline using `joblib`.
14. Load the saved pipeline and test inference on a new sample review.

## Machine Learning Pipeline

The final model uses a complete scikit-learn pipeline.

### Text Features

The text columns `Title` and `Review Text` are combined and processed using NLP techniques. The text preprocessing includes:

- Lowercasing
- URL removal
- Punctuation removal
- Number removal
- Extra whitespace normalization
- TF-IDF vectorization
- Unigram and bigram feature extraction

### Numerical Features

Numerical features are processed using:

- Median imputation with `SimpleImputer`
- Feature scaling with `StandardScaler`

### Categorical Features

Categorical features are processed using:

- Most frequent value imputation with `SimpleImputer`
- One-hot encoding with `OneHotEncoder`
- Unknown category handling using `handle_unknown="ignore"`

### Classifier

The classification model used is:

```python
LogisticRegression
```

Logistic Regression was selected because it performs well for binary classification tasks and sparse TF-IDF text features.

## Hyperparameter Tuning

Hyperparameter tuning was performed using `GridSearchCV` with cross-validation. The tuning process tested different values for:

- TF-IDF maximum number of features
- TF-IDF n-gram range
- Logistic Regression regularization strength `C`

Example parameter grid:

```python
param_grid = {
    "preprocessor__text__tfidf__max_features": [2000, 3000, 5000],
    "preprocessor__text__tfidf__ngram_range": [(1, 1), (1, 2)],
    "classifier__C": [0.1, 1.0, 10.0]
}
```

## Model Evaluation

The model was evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Classification report
- Confusion matrix

The baseline Logistic Regression pipeline achieved:

```text
Accuracy:  0.8726
Precision: 0.9599
Recall:    0.8821
F1-score:  0.9193
```

## Project Visualizations

The following figures show key outputs generated during the data exploration, model training, hyperparameter tuning, and final model evaluation stages.

### Numerical Feature Distributions

This visualization shows the distribution of the numerical features used in the project, including customer age and positive feedback count.

![Numerical Feature Distributions](screenshot/Numerical_Feature_Distributions.png)

### GridSearchCV Hyperparameter Tuning

This figure shows the output related to the GridSearchCV hyperparameter tuning process used to select the best model configuration.

![GridSearchCV Results](screenshot/GridSearchCV.png)

### Tuned Logistic Regression Pipeline Confusion Matrix

This confusion matrix shows the classification performance of the tuned Logistic Regression pipeline on the test set.

![Tuned Logistic Regression Pipeline](screenshot/Tuned_Logistic_Regression_Pipeline.png)

### Baseline vs Tuned Model Performance

This chart compares the baseline Logistic Regression pipeline and the tuned Logistic Regression pipeline using accuracy, precision, recall, and F1-score.

![Baseline vs Tuned Model Performance](screenshot/Baseline_vs_Tuned_Model_Performance.png)

The tuned model was evaluated on the held-out test set and compared with the baseline model using a performance table and bar chart.

## Inference

The final trained pipeline was saved using `joblib`:

```python
joblib.dump(final_model, "fashion_recommendation_pipeline.pkl")
```

The saved pipeline was loaded again and used to predict whether a new customer review would result in a product recommendation. The model also returned prediction probabilities for both classes:

- Not Recommend
- Recommend

This confirms that the complete pipeline can be reused for inference without manually applying preprocessing steps outside the pipeline.

## Testing

There are no automated unit tests included in this project. The notebook validates the pipeline by:

- Training the model without errors.
- Generating predictions on the test set.
- Computing classification metrics.
- Displaying a confusion matrix.
- Running hyperparameter tuning.
- Saving and reloading the trained pipeline.
- Making predictions on a new sample review.

## Built With

- [Python](https://www.python.org/) - Programming language used for data processing and modeling.
- [pandas](https://pandas.pydata.org/) - Data loading and manipulation.
- [NumPy](https://numpy.org/) - Numerical computing.
- [Matplotlib](https://matplotlib.org/) - Data visualization.
- [scikit-learn](https://scikit-learn.org/) - Machine learning pipeline, preprocessing, modeling, tuning, and evaluation.
- [spaCy](https://spacy.io/) - NLP library included as part of the project environment.
- [joblib](https://joblib.readthedocs.io/) - Saving and loading the trained pipeline.

## Conclusion

This project demonstrates a complete end-to-end machine learning workflow for predicting customer product recommendations from mixed data types. The final pipeline handles numerical, categorical, and text features in a single reproducible workflow. It includes data exploration, preprocessing, NLP feature extraction, model training, hyperparameter tuning, evaluation, model persistence, and inference.

## License

This project is provided for educational purposes as part of a Udacity machine learning pipeline project.
