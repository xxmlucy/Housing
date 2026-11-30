<div align="center">

# Cook County Housing

Exploratory analysis, feature engineering, and linear regression for home sale prices in Cook County, Illinois

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Course](https://img.shields.io/badge/UC%20Berkeley-Data%20100-003262)

<img src="docs/images/top20_neighborhoods_log_sale_price.png" alt="Log sale price distribution for the 20 most common neighborhoods" width="620">

</div>

## Overview

A two-part project that predicts house sale prices from Cook County Assessor's Office (CCAO) data: about 205k property sales with 62 features. It was built as Project 1 for UC Berkeley's Data 100 (Principles and Techniques of Data Science), Spring 2022. **Part A** covers EDA and feature engineering. **Part B** builds reusable preprocessing pipelines, fits and compares linear regression models, and discusses fairness in property tax assessment. That includes the regressive assessment problem reported by the Chicago Tribune.

## Highlights

- Log-transformed the heavily skewed `Sale Price` and removed outliers to reveal its distribution
- Extracted the bedroom count from free-text `Description` fields with regex
- Created an `in_expensive_neighborhood` indicator from neighborhood median prices, and one-hot encoded `Roof Material` and `Fireplaces`
- Defined preprocessing as `pipe`-based pipelines of (function, args, kwargs) steps so that train and test data get identical transforms, including my own `process_data_fm` for the custom model
- Designed my own model with nine engineered features: log land, building, and lot size; log assessor estimates; bedrooms; and one-hot fireplace counts

## Results

| Log sale price distribution | Bedrooms vs. log sale price |
| --- | --- |
| ![Log sale price](docs/images/log_sale_price_distribution.png) | ![Bedrooms vs price](docs/images/bedrooms_vs_log_sale_price.png) |

**Guided models** (scikit-learn `LinearRegression`, from the notebook outputs):

| Model | Features | Train RMSE (log) | Test RMSE (log) | Test RMSE ($) |
| --- | --- | --- | --- | --- |
| 1 | Bedrooms | 0.903 | 0.907 | $310,679 |
| 2 | Bedrooms + Log Building Sq Ft | 0.804 | 0.811 | $254,880 |

Adding building size cut test RMSE by about 18% in dollar terms. It also flipped the bedrooms coefficient from +0.50 to −0.03, because building size absorbs most of the bedroom signal.

<p align="center"><img src="docs/images/model2_test_residuals.png" alt="Residuals vs. true log sale price for model 2" width="560"></p>

The residual plot shows that model 2 **overestimates cheap homes and underestimates expensive ones**. Used for assessments, it would produce *regressive* taxation, the same fairness issue the CCAO faced.

The custom model's predictions on the contest test set were submitted to the course autograder. Its score is not recorded in the notebook.

## Approach

1. **EDA (1A):** distribution and box plots, correlation of bedrooms with price, and neighborhood comparisons across 193 neighborhood codes (top 20 shown above).
2. **Feature engineering (1A):** outlier removal, log transforms, regex extraction, binning neighborhoods by median price, and categorical encoding.
3. **Modeling (1B):** 80/20 train/test split, pipeline-based preprocessing, OLS fits, RMSE on log and dollar scales, and residual analysis.
4. **Context (1B):** written answers on who cares about home valuations, what makes an assessment fair, and the CCAO's transparency efforts.

## Project Structure

```
.
├── notebooks/
│   ├── proj1a_eda_feature_engineering.ipynb   # Part A: EDA + feature engineering
│   └── proj1b_price_regression.ipynb          # Part B: pipelines, regression, fairness
├── docs/images/                               # plots extracted from the notebooks
└── README.md
```

## Getting Started

The notebooks read the course-provided `cook_county_data.zip`, which is **not included** in this repo. It contains `cook_county_train.csv`, `cook_county_test.csv`, and `cook_county_contest_test.csv`; the notebooks also mention `codebook.txt`. Part B also imports `feature_func.py`, a course-provided module with the Part A feature functions. Place these files in `notebooks/` next to the notebooks. The saved outputs let you read the analysis without them.

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook notebooks/
```

The autograder cells (`otter`, `grader.check(...)`) need the course's test files and can be skipped.

## Tech Stack

Python, Jupyter, pandas, NumPy, scikit-learn, Matplotlib, seaborn

## Acknowledgments

Built for **UC Berkeley Data 100: Principles and Techniques of Data Science** (Spring 2022). The project skeleton, questions, data, and autograder tests were provided by the course staff. I wrote the solution code, the custom model, and the written answers. The classmates I discussed the project with are credited at the top of each notebook.
