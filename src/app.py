import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from dotenv import load_dotenv

from data_loader import load_data
from data_cleaning import clean_data

from analysis import (
    calculate_correlations,
    create_correlation_heatmap,
    create_grade_correlation_chart
)

from statistical_analysis import (
    detect_outliers,
    generate_group_analyses,
    perform_hypothesis_tests,
    verify_dataset_statistics,
    statistical_diagnostics,
    calculate_effect_sizes
)

from machine_learning import (
    compare_prediction_scenarios,
    create_prediction_plot,
    get_feature_importance,
    create_feature_importance_plot,
    create_residual_plot
)

from ai_assistant import ask_research_assistant


load_dotenv()

st.set_page_config(
    page_title="Student Performance Analysis",
    layout="wide"
)

st.title("Student Academic Performance Analysis")
st.caption("CSC 405 - Individual Data Science Project")


# Load and clean dataset

raw_df = load_data()
df, cleaning_report = clean_data(raw_df)


# Cache machine learning results

@st.cache_data
def run_machine_learning(data):
    return compare_prediction_scenarios(data)



# Dashboard navigation

st.sidebar.title("Student Performance")
st.sidebar.caption("CSC 405 | Data Science Project")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Data Quality",
        "Outlier Detection",
        "Exploratory Analysis",
        "Group Analysis",
        "Correlation Analysis",
        "Hypothesis Testing",
        "Machine Learning",
        "AI Verification",
        "AI Research Assistant",
        "Research Conclusions",
        "Full Report & PDF Export"
    ]
)

st.sidebar.divider()
st.sidebar.metric("Total Students", len(df))
st.sidebar.metric(
    "Average Final Grade",
    f"{df['G3'].mean():.2f}"
)
st.sidebar.metric(
    "Pass Rate",
    f"{(df['G3'] >= 10).mean() * 100:.2f}%"
)

st.sidebar.divider()
st.sidebar.caption("Portuguese Student Performance Dataset")

group_analyses = generate_group_analyses(df)


if page == 'Overview':

    # Dataset overview

    st.header("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", len(df))

    col2.metric(
        "Original Features",
        raw_df.shape[1]
    )

    col3.metric(
        "Average Final Grade",
        f"{df['G3'].mean():.2f}"
    )

    col4.metric(
        "Pass Rate",
        f"{(df['G3'] >= 10).mean() * 100:.2f}%"
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        width="stretch"
    )


if page == 'Data Quality':

    # Data quality report

    st.header("Data Quality Report")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Missing Values",
        cleaning_report["Missing Values"]
    )

    col2.metric(
        "Duplicate Records",
        cleaning_report["Duplicate Records"]
    )

    col3.metric(
        "Invalid Grades",
        cleaning_report["Invalid Grades"]
    )

    if all(
        cleaning_report[key] == 0
        for key in [
            "Missing Values",
            "Duplicate Records",
            "Invalid Grades"
        ]
    ):

        st.success(
            "Dataset passed all data quality checks."
        )

    else:

        st.warning(
            "Some data quality issues were detected."
        )

    st.subheader("Descriptive Statistics")

    st.dataframe(
        df.describe(),
        width="stretch"
    )

    st.divider()


if page == 'Outlier Detection':

    # Outlier detection

    st.header("Outlier Detection")

    st.write(
        "The Interquartile Range (IQR) method identifies "
        "potential outliers in selected numerical variables."
    )

    outlier_results = detect_outliers(df)

    st.dataframe(
        outlier_results.round(3),
        width="stretch",
        hide_index=True
    )

    selected_variable = st.selectbox(
        "Select a variable for outlier visualization",
        ["age", "absences", "G1", "G2", "G3"]
    )

    fig, ax = plt.subplots(figsize=(10, 3))

    sns.boxplot(
        x=df[selected_variable],
        color="skyblue",
        ax=ax
    )

    ax.set_title(
        f"Outlier Analysis: {selected_variable}"
    )

    ax.set_xlabel(selected_variable)

    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "Potential outliers are retained because unusual "
        "grades and absence counts may represent genuine "
        "student experiences rather than data entry errors. "
        "An IQR flag alone does not justify removing a record."
    )

    st.divider()


if page == 'Exploratory Analysis':

    # Exploratory data analysis

    st.header("Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Final Grade Distribution")

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.histplot(
            df["G3"],
            bins=[i - 0.5 for i in range(22)],
            binrange=(0, 20),
            kde_kws={"cut": 0, "clip": (0, 20)},
            kde=True,
            color="royalblue",
            ax=ax
        )

        ax.set_xlabel("Final Grade")
        ax.set_ylabel("Number of Students")

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        st.subheader("Academic Performance Categories")

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.countplot(
            data=df,
            x="performance",
            order=[
                "Fail",
                "Average",
                "Good",
                "Excellent"
            ],
            color="seagreen",
            ax=ax
        )

        ax.set_xlabel("Performance Category")
        ax.set_ylabel("Number of Students")

        st.pyplot(fig)
        plt.close(fig)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Study Time vs Final Grade")

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.boxplot(
            data=df,
            x="studytime",
            y="G3",
            color="skyblue",
            ax=ax
        )

        ax.set_xticks(range(4), [f"{i} (n={sum(df.studytime == i)})" for i in range(1, 5)])
        ax.set_xlabel("Weekly Study Time Category")
        ax.set_ylabel("Final Grade")

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        st.subheader("Absences vs Final Grade")

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.scatterplot(
            data=df,
            x="absences",
            y="G3",
            color="darkorange",
            alpha=0.6,
            ax=ax
        )

        ax.set_xlabel("Number of Absences")
        ax.set_ylabel("Final Grade")

        st.pyplot(fig)
        plt.close(fig)

    st.divider()


if page == 'Group Analysis':

    # Group-by and aggregation analysis

    st.header("Group-by and Aggregation Analysis")

    st.write(
        "Compare academic performance across different "
        "student characteristics using aggregated statistics."
    )

    group_analyses = generate_group_analyses(df)

    selected_group = st.selectbox(
        "Select a student characteristic",
        list(group_analyses.keys())
    )

    group_summary = group_analyses[selected_group]

    st.dataframe(
        group_summary,
        width="stretch",
        hide_index=True
    )

    group_column = group_summary.columns[0]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        group_summary[group_column].astype(str),
        group_summary["Average_Grade"],
        yerr=[(group_summary["Average_Grade"]-group_summary["CI_Lower"]).clip(lower=0), (group_summary["CI_Upper"]-group_summary["Average_Grade"]).clip(lower=0)],
        capsize=4,
        color="steelblue"
    )

    ax.axhline(
        y=10,
        color="red",
        linestyle="--",
        label="Passing Grade"
    )

    st.caption("Error bars: unadjusted 95% t confidence intervals for group means; not pairwise significance tests.")
    ax.set_title(
        f"Average Final Grade by {selected_group}"
    )

    ax.set_xlabel(selected_group)
    ax.set_ylabel("Average Final Grade")
    ax.set_ylim(0, 20)
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    st.divider()


if page == 'Correlation Analysis':

    # Correlation analysis

    st.header("Correlation Analysis")

    st.write(
        "Pearson correlation measures the strength and "
        "direction of linear relationships between numerical variables."
    )

    correlation_matrix, grade_correlations = (
        calculate_correlations(df)
    )

    st.subheader("Correlation Heatmap")

    fig = create_correlation_heatmap(df)

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Factors Associated with Final Grade")

    fig = create_grade_correlation_chart(df)

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Correlation Results")

    correlation_table = (
        grade_correlations
        .rename("Correlation with Final Grade")
        .reset_index()
    )

    correlation_table.columns = [
        "Variable",
        "Correlation with Final Grade"
    ]

    st.dataframe(
        correlation_table.round(4),
        width="stretch",
        hide_index=True
    )

    col1, col2 = st.columns(2)

    positive = grade_correlations[
        grade_correlations > 0
    ]

    negative = grade_correlations[
        grade_correlations < 0
    ]

    if not positive.empty:

        col1.metric(
            "Strongest Positive Correlation",
            positive.idxmax(),
            f"{positive.max():.3f}",
            delta_color="off"
        )

    if not negative.empty:

        col2.metric(
            "Strongest Negative Correlation",
            negative.idxmin(),
            f"{negative.min():.3f}",
            delta_color="off"
        )

    st.info(
        "Correlation does not imply causation."
    )

    st.divider()


if page == 'Hypothesis Testing':

    # Formal hypothesis testing

    st.header("Formal Hypothesis Testing")

    st.write(
        "Six statistical hypothesis tests investigate "
        "associations and differences in academic performance."
    )

    alpha = st.selectbox(
        "Select significance level",
        [0.05, 0.01, 0.10]
    )

    hypothesis_results = perform_hypothesis_tests(
        df,
        alpha
    )

    hypothesis_results["Adjusted P-Value"] = (
        hypothesis_results["P-Value"] *
        len(hypothesis_results)
    ).clip(upper=1)

    hypothesis_results["Adjusted Decision"] = (
        hypothesis_results["Adjusted P-Value"].apply(
            lambda p: (
                "Test inconclusive"
                if pd.isna(p)
                else "Reject H0"
                if p < alpha
                else "Fail to reject H0"
            )
        )
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Hypotheses Tested",
        len(hypothesis_results)
    )

    col2.metric(
        "Significant Results",
        (
            hypothesis_results["Adjusted Decision"]
            == "Reject H0"
        ).sum()
    )

    col3.metric(
        "Non-Significant Results",
        (
            hypothesis_results["Adjusted Decision"]
            == "Fail to reject H0"
        ).sum()
    )

    st.subheader("Hypothesis Testing Results")

    display_results = hypothesis_results.copy()

    for column in [
        "P-Value",
        "Adjusted P-Value"
    ]:

        display_results[column] = (
            display_results[column].map(
                lambda p: f"{p:.6g}"
            )
        )

    display_results["Test Statistic"] = (
        display_results["Test Statistic"].round(4)
    )

    st.dataframe(
        display_results,
        width="stretch",
        hide_index=True
    )

    st.subheader("Effect Sizes")
    st.dataframe(calculate_effect_sizes(df).round(4), hide_index=True, width="stretch")
    st.subheader("Assumption Checks and Sensitivity Analysis")
    diagnostics = statistical_diagnostics(df)
    diagnostics["P-Value"] = diagnostics["P-Value"].map(lambda p: f"{p:.6g}")
    st.dataframe(diagnostics, hide_index=True, width="stretch")
    st.caption("Diagnostic and sensitivity p-values are exploratory and not part of the six-test Bonferroni family. Shapiro-Wilk can detect minor departures; Levene assesses variance equality. Independence cannot be verified from these tests. Kruskal-Wallis and Spearman address different estimands from ANOVA and Pearson.")
    st.subheader("Detailed Hypothesis Interpretations")

    for _, result in hypothesis_results.iterrows():

        with st.expander(result["Hypothesis"]):

            st.write(
                "**Statistical Test:**",
                result["Statistical Test"]
            )

            st.write("**Test justification:**", result["Test Justification"])
            st.write(
                "**Null Hypothesis:**",
                result["Null Hypothesis (H0)"]
            )

            st.write(
                "**Alternative Hypothesis:**",
                result["Alternative Hypothesis (H1)"]
            )

            st.write(
                "**Test Statistic:**",
                f"{result['Test Statistic']:.4f}"
            )

            st.write(
                "**P-Value:**",
                f"{result['P-Value']:.6g}"
            )

            st.write(
                "**Bonferroni Adjusted P-Value:**",
                f"{result['Adjusted P-Value']:.6g}"
            )

            st.write(
                "**Significance Level:**",
                result["Significance Level"]
            )

            if result["Adjusted Decision"] == "Reject H0":

                st.success(
                    "Reject the null hypothesis. "
                    "There is statistically significant "
                    "evidence supporting the alternative hypothesis."
                )

            elif result["Adjusted Decision"] == "Fail to reject H0":

                st.warning(
                    "Fail to reject the null hypothesis. "
                    "There is insufficient statistical evidence "
                    "to support the alternative hypothesis."
                )

            else:

                st.warning(
                    "The statistical test is inconclusive."
                )

    st.info(
        "Bonferroni correction accounts for multiple tests. "
        "Statistical significance does not necessarily indicate "
        "practical importance or causation. "
        "Test assumptions must also be evaluated."
    )

    st.divider()


if page == 'Machine Learning':

    # Machine learning and predictive analysis

    st.header("Machine Learning and Predictive Analysis")

    st.write(
        "Linear Regression and Random Forest models "
        "are used to predict students' final grades."
    )

    st.markdown(
        """
        **Prediction scenarios:**

        - With Previous Grades: Includes G1 and G2.
        - Without Previous Grades: Excludes G1 and G2.

        Both scenarios use the same reproducible
        80/20 train-test split.
        """
    )

    with st.spinner("Training machine learning models..."):

        ml_results = run_machine_learning(df)

    comparison = ml_results["comparison"]

    full_results = ml_results["full_results"]

    early_results = ml_results["early_results"]


    # Training and testing information

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Training Students",
        full_results["training_size"]
    )

    col2.metric(
        "Testing Students",
        full_results["testing_size"]
    )

    col3.metric(
        "Features With Previous Grades",
        full_results["feature_count"]
    )

    col4.metric(
        "Features Without Previous Grades",
        early_results["feature_count"]
    )


    # Model comparison

    st.subheader("Model Performance Comparison")

    st.dataframe(
        comparison.round(4),
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Lower MAE and RMSE indicate smaller prediction errors. "
        "Higher R² indicates better predictive performance."
    )


    # Compare model evaluation metrics

    selected_metric = st.selectbox(
        "Select an evaluation metric",
        ["MAE", "RMSE", "R2"]
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=comparison,
        x="Model",
        y=selected_metric,
        hue="Scenario",
        ax=ax
    )

    ax.set_title(
        f"Model Comparison: {selected_metric}"
    )

    ax.set_xlabel("Machine Learning Model")

    ax.set_ylabel(selected_metric)

    ax.axhline(
        y=0,
        color="black",
        linewidth=0.8
    )

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


    # Select prediction scenario

    st.subheader("Detailed Model Evaluation")

    selected_scenario = st.selectbox(
        "Select prediction scenario",
        [
            "With Previous Grades",
            "Without Previous Grades"
        ]
    )

    if selected_scenario == "With Previous Grades":

        scenario_results = full_results

    else:

        scenario_results = early_results


    st.subheader("Five-fold Cross-validation (training data only)")
    st.dataframe(scenario_results["cv_results"].round(4), hide_index=True, width="stretch")
    st.caption("Fold means and sample standard deviations; the held-out test set is not used in cross-validation. No hyperparameter tuning was performed.")
    # Select model

    selected_model = st.selectbox(
        "Select machine learning model",
        [
            "Linear Regression",
            "Random Forest"
        ]
    )

    model_metrics = scenario_results["results"]

    selected_metrics = model_metrics.loc[
        model_metrics["Model"] == selected_model
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Mean Absolute Error",
        f"{selected_metrics['MAE']:.4f}"
    )

    col2.metric(
        "Root Mean Squared Error",
        f"{selected_metrics['RMSE']:.4f}"
    )

    col3.metric(
        "R² Score",
        f"{selected_metrics['R2']:.4f}"
    )


    # Actual versus predicted grades

    y_test = scenario_results["y_test"]

    predictions = scenario_results["predictions"][
        selected_model
    ]

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Actual vs Predicted Grades")

        fig = create_prediction_plot(
            y_test,
            predictions,
            selected_model
        )

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        st.subheader("Residual Analysis")

        fig = create_residual_plot(
            y_test,
            predictions,
            selected_model
        )

        st.pyplot(fig)
        plt.close(fig)


    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(y_test.to_numpy() - predictions, bins=20)
    ax.set(xlabel="Residual (actual minus predicted)", ylabel="Count", title="Residual distribution")
    st.pyplot(fig)
    plt.close(fig)
    # Prediction results table

    st.subheader("Individual Prediction Results")

    prediction_table = pd.DataFrame({
        "Actual Grade": y_test.to_numpy(),
        "Predicted Grade": predictions
    })

    prediction_table["Residual"] = (
        prediction_table["Actual Grade"] -
        prediction_table["Predicted Grade"]
    )

    prediction_table["Absolute Error"] = (
        prediction_table["Residual"].abs()
    )

    st.dataframe(
        prediction_table.round(3),
        width="stretch",
        hide_index=True
    )


    # Download predictions

    st.download_button(
        label="Download Prediction Results",
        data=prediction_table.to_csv(index=False),
        file_name="prediction_results.csv",
        mime="text/csv"
    )


    # Random Forest feature importance

    st.subheader("Random Forest Feature Importance")

    random_forest_pipeline = scenario_results["models"][
        "Random Forest"
    ]

    importance = get_feature_importance(
        random_forest_pipeline
    )

    top_n = st.slider(
        "Number of important features to display",
        min_value=5,
        max_value=min(20, len(importance)),
        value=10
    )

    fig = create_feature_importance_plot(
        importance,
        top_n
    )

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(
        importance.head(top_n).round(4),
        width="stretch",
        hide_index=True
    )

    st.info(
        "Feature importance measures how much a feature "
        "contributes to Random Forest predictions. "
        "It does not establish causation and may be "
        "affected by correlated features."
    )


    st.subheader("Held-out Permutation Importance (Random Forest)")
    perm = scenario_results["permutation"].head(top_n)
    st.dataframe(perm.round(4), hide_index=True, width="stretch")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(perm.Feature[::-1], perm.Importance[::-1], xerr=perm.SD[::-1])
    ax.set_xlabel("Increase in MAE after shuffling (grade points)")
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Five shuffles per original feature; bars show shuffle variability, not confidence intervals. Correlated features can mask importance. Do not use this test-set analysis to tune models.")
    # Best performing model

    st.subheader("Best Performing Model")

    candidate_models = comparison[
        comparison["Model"] != "Baseline"
    ]

    best_model = candidate_models.loc[
        candidate_models["RMSE"].idxmin()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Best Model by RMSE",
        best_model["Model"]
    )

    col2.metric(
        "Lowest RMSE",
        f"{best_model['RMSE']:.4f}"
    )

    col3.metric(
        "Corresponding R²",
        f"{best_model['R2']:.4f}"
    )

    st.write(
        "**Prediction Scenario:**",
        best_model["Scenario"]
    )

    st.caption(
        "The best model is identified using the lowest RMSE "
        "on this held-out test set. Additional validation "
        "would be required to confirm generalizability."
    )

    st.download_button(
        label="Download Model Comparison",
        data=comparison.to_csv(index=False),
        file_name="model_comparison.csv",
        mime="text/csv"
    )

    st.warning(
        "Models are intended for educational analysis. "
        "Predictions should not be used to make high-stakes "
        "decisions about individual students."
    )

    st.divider()


if page == 'AI Verification':

    # Numerical verification of AI findings

    st.header("Verification of AI-Generated Findings")

    st.write(
        "The following statistics are calculated directly "
        "using Python and Pandas rather than generated by AI."
    )

    verified_statistics = verify_dataset_statistics(df)

    verification_table = pd.DataFrame(
        list(verified_statistics.items()),
        columns=["Statistic", "Verified Value"]
    )

    verification_table["Verified Value"] = (
        verification_table["Verified Value"].round(4)
    )

    st.dataframe(
        verification_table,
        width="stretch",
        hide_index=True
    )

    st.subheader("Verified Performance Categories")

    performance_table = (
        df["performance"]
        .value_counts()
        .rename_axis("Performance Category")
        .reset_index(name="Student Count")
    )

    st.dataframe(
        performance_table,
        width="stretch",
        hide_index=True
    )

    st.subheader("Verified Study Time Statistics")

    st.dataframe(
        group_analyses["Study Time"],
        width="stretch",
        hide_index=True
    )

    st.subheader("Verified Previous Failure Statistics")

    st.dataframe(
        group_analyses["Previous Failures"],
        width="stretch",
        hide_index=True
    )

    st.divider()


if page == 'AI Research Assistant':

    # Dataset-aware AI research assistant

    st.header("AI Research Assistant")

    st.write(
        "Ask questions about student academic performance. "
        "The AI assistant uses statistical evidence "
        "from the student performance dataset."
    )

    model = st.selectbox(
        "Select AI Model",
        [
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite"
        ]
    )

    st.subheader("Suggested Research Questions")

    suggested_question = st.selectbox(
        "Choose a research question",
        [
            "Enter my own question",
            "How is study time associated with final grades?",
            "How are absences associated with academic performance?",
            "Which factors have the strongest correlation with final grades?",
            "How are previous academic failures related to final grades?",
            "How strongly are previous grades associated with final grades?",
            "What are the main findings and limitations of this dataset?"
        ]
    )

    if suggested_question == "Enter my own question":

        prompt = st.text_area(
            "Enter your research question"
        )

    else:

        prompt = st.text_area(
            "Enter your research question",
            value=suggested_question,
            key=suggested_question
        )

    if st.button("Ask Gemini"):

        if prompt.strip():

            with st.spinner(
                "Analyzing dataset and generating response..."
            ):

                try:

                    response = ask_research_assistant(
                        df,
                        prompt,
                        model
                    )

                    st.success(
                        "Dataset-based response generated successfully!"
                    )

                    st.markdown(response)

                except Exception as e:

                    st.error(
                        f"Unable to generate response: {e}"
                    )

        else:

            st.warning(
                "Please enter a research question."
            )

    st.caption(
        "AI-generated interpretations should be verified "
        "against the statistical results. Correlation "
        "does not establish causation."
    )


if page == "Research Conclusions":

    st.header("Research Findings and Conclusions")

    st.subheader("Overall Academic Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Students", len(df))

    col2.metric(
        "Average Final Grade",
        f"{df['G3'].mean():.2f}"
    )

    col3.metric(
        "Pass Rate",
        f"{(df['G3'] >= 10).mean() * 100:.2f}%"
    )

    st.subheader("Key Statistical Findings")

    st.markdown("""
    - Previous grades are strongly associated with final grades.
    - Study time has a positive association with final grades.
    - Previous academic failures have a negative association
      with final grades.
    - Absences have a weak negative correlation with final grades.
    - Correlation does not establish causation.
    """)

    st.subheader("Hypothesis Testing Conclusions")

    conclusions = perform_hypothesis_tests(df)
    conclusions["Adjusted P-Value"] = (conclusions["P-Value"] * len(conclusions)).clip(upper=1)
    conclusions["Adjusted Decision"] = conclusions["Adjusted P-Value"].apply(lambda p: "Test inconclusive" if pd.isna(p) else "Reject H0" if p < 0.05 else "Fail to reject H0")
    st.dataframe(conclusions[["Hypothesis", "Adjusted P-Value", "Adjusted Decision"]], hide_index=True, width="stretch")
    st.caption("Six primary tests, Bonferroni correction at alpha 0.05. Non-significance is not proof of no effect.")

    st.subheader("Machine Learning Findings")

    ml_results = run_machine_learning(df)

    comparison = ml_results["comparison"]

    st.dataframe(
        comparison.round(4),
        hide_index=True,
        width="stretch"
    )

    st.markdown("""
    - Linear Regression with previous grades achieved
      the lowest RMSE of 1.2149 and an R-squared of 0.8487.
    - Random Forest with previous grades achieved
      the lowest MAE of 0.7487.
    - Removing previous grades substantially reduced
      predictive performance.
    - Random Forest performed better than Linear Regression
      when previous grades were excluded.
    """)

    st.subheader("Critical Evaluation of AI")

    st.markdown("""
    - Six research responses and four retrospective methodology evaluations were reviewed.
    - Numerical claims should be compared with the Python verification tables.
    - Weak correlation should not be confused with
      weak statistical power.
    - Observed grade ranges should not be confused
      with the official grading scale.
    - Group averages cannot establish individual
      probabilities of passing.
    - AI-generated interpretations require human
      verification and statistical validation.
    """)

    st.subheader("Research Limitations")

    st.markdown("""
    - The dataset contains students from two Portuguese schools.
    - Findings may not generalize to other populations.
    - Observational data cannot establish causal relationships.
    - Some student characteristics are self-reported.
    - Model evaluation uses one held-out split and five-fold cross-validation within training data.
    - Some variables may not be available early in the school year.
    - AI responses may contain inaccurate interpretations.
    """)

    st.subheader("Future Research")

    st.markdown("""
    - Collect data from additional schools.
    - Explore nested validation, external validation and hyperparameter tuning.
    - Investigate additional academic and socioeconomic factors.
    - Evaluate model fairness across student groups.
    - Improve AI response verification.
    """)

    st.success(
        "The project combines statistical analysis, "
        "machine learning, data visualization and "
        "AI-assisted research."
    )


if page == "Full Report & PDF Export":
    st.header("Full Report & PDF Export")
    st.write("Generate the complete PDF using the loaded dataset and project analysis functions.")
    if st.button("Generate Full PDF Report", type="primary"):
        from report_export import generate_report
        with st.spinner("Generating report..."):
            st.session_state["report_pdf"] = generate_report(raw_df, df, run_machine_learning(df))
    if "report_pdf" in st.session_state:
        st.download_button("Download Full Report as PDF", data=st.session_state["report_pdf"], file_name="Student_Academic_Performance_Report.pdf", mime="application/pdf")
    st.markdown("[GitHub repository](https://github.com/yashwanthsaivanukuru/Student-Performance-Analysis)")
