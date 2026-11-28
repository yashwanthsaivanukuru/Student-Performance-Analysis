# Student Academic Performance Analysis

## CSC 405 - Individual Data Science Project

## Project Overview

This project investigates the factors associated with student
academic performance using statistical analysis, machine learning,
data visualization, and generative AI.

An interactive Streamlit dashboard allows users to explore student
characteristics, analyze academic outcomes, compare predictive
models, and ask dataset-related research questions using Google
Gemini through LangChain.

## Dataset

- Source: UCI Machine Learning Repository
- Dataset: Student Performance
- File: student-por.csv
- Total students: 649
- Original variables: 33
- Target variable: G3 (final grade)
- Grading scale: 0–20

Dataset source:
https://archive.ics.uci.edu/dataset/320/student+performance

## Research Objectives

1. Identify factors associated with student academic performance.
2. Investigate relationships between study time, absences,
   previous failures, and final grades.
3. Conduct formal statistical hypothesis tests.
4. Compare machine learning models for predicting final grades.
5. Evaluate predictive performance with and without previous grades.
6. Critically evaluate AI-generated statistical interpretations.

## Application Features

- Dataset overview and descriptive statistics
- Data cleaning and quality validation
- IQR-based outlier detection
- Exploratory data visualization
- Group-by and aggregation analysis
- Pearson correlation analysis
- Five formal hypothesis tests
- Bonferroni correction for multiple testing
- Linear Regression
- Random Forest Regression
- Baseline model comparison
- Feature importance analysis
- Residual analysis
- Downloadable prediction results
- Gemini-powered AI research assistant
- Independent verification of AI-generated statistics
- Research findings and conclusions
- Interactive sidebar navigation

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- Streamlit
- LangChain
- Google Gemini API
- Python-dotenv

## Project Structure

```text
Student-Performance-Analysis/
├── .streamlit/
│   └── config.toml
├── data/
│   └── student-por.csv
├── src/
│   ├── app.py
│   ├── data_loader.py
│   ├── data_cleaning.py
│   ├── analysis.py
│   ├── statistical_analysis.py
│   ├── machine_learning.py
│   ├── ai_assistant.py
│   └── list_models.py
├── .env.example
├── .gitignore
├── requirements.txt
├── AI_COLLABORATION.md
└── README.md
```

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows Command Prompt:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## API Configuration

Create a .env file in the project root using .env.example
as a template.

Add your Google Gemini API key:

```env
GOOGLE_API_KEY=your_google_api_key_here
```

API keys should never be committed to GitHub.

## Running the Application

From the project root, run:

```bash
python -m streamlit run src/app.py
```

Open the local application in your browser:

http://localhost:8501

## Key Statistical Findings

- Total students: 649
- Average final grade: 11.906
- Overall pass rate: 84.59%
- G1 correlation with G3: 0.8264
- G2 correlation with G3: 0.9185
- Study time correlation: 0.2498
- Absences correlation: -0.0914
- Previous failures correlation: -0.3933

Previous grades have the strongest observed linear associations
with final academic performance.

## Hypothesis Testing

Five statistical tests were conducted using a significance
level of 0.05 and Bonferroni correction.

| Factor | Statistical Test | Adjusted P-Value | Decision |
|---|---|---:|---|
| Study Time | One-Way ANOVA | 2.85287e-9 | Reject H0 |
| Absences | Pearson Correlation | 0.099478 | Fail to reject H0 |
| Previous Failures | Kruskal-Wallis | 1.94987e-27 | Reject H0 |
| Gender | Welch's T-Test | 0.00562285 | Reject H0 |
| Internet Access | Welch's T-Test | 0.00157665 | Reject H0 |

Four hypotheses produced statistically significant results
after correction. These conclusions are conditional on the
assumptions of the statistical tests.

## Machine Learning Results

The models were evaluated using an 80/20 train-test split,
with 519 training students and 130 testing students.

| Scenario | Model | MAE | RMSE | R2 |
|---|---|---:|---:|---:|
| With Previous Grades | Baseline | 2.3946 | 3.1726 | -0.0322 |
| With Previous Grades | Linear Regression | 0.7651 | 1.2149 | 0.8487 |
| With Previous Grades | Random Forest | 0.7487 | 1.2437 | 0.8414 |
| Without Previous Grades | Baseline | 2.3946 | 3.1726 | -0.0322 |
| Without Previous Grades | Linear Regression | 2.1564 | 2.8618 | 0.1602 |
| Without Previous Grades | Random Forest | 2.0485 | 2.8112 | 0.1896 |

Linear Regression achieved the lowest RMSE and highest R2
when previous grades were included.

Random Forest achieved the lowest MAE with previous grades
and performed better than Linear Regression when previous
grades were excluded.

## AI Integration

The application uses Google Gemini through LangChain to
generate dataset-aware research responses.

Statistical summaries and correlations are provided to the
AI model as context.

AI-generated numerical findings are independently compared
against Python calculations. Interpretations are critically
evaluated rather than accepted without verification.

See AI_COLLABORATION.md for additional details.

## Limitations

- The dataset represents students from two Portuguese schools.
- Observational associations do not establish causation.
- Some variables are self-reported.
- Model evaluation uses a single train-test split.
- Statistical test assumptions require further assessment.
- Some predictors may not be available early in the school year.
- AI-generated responses may contain interpretation errors.

## Future Improvements

- Cross-validation and hyperparameter tuning
- Additional datasets from other schools
- Model fairness evaluation
- Improved AI response verification
- Additional predictive algorithms

## Reference

Cortez, P., and Silva, A. (2008).
Using Data Mining to Predict Secondary School Student Performance.

UCI Machine Learning Repository:
Student Performance Dataset.
https://doi.org/10.24432/C5TG7T