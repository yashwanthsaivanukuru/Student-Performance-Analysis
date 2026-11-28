import pandas as pd
import numpy as np
from scipy import stats


# 1. Outlier detection using IQR

def detect_outliers(df):

    results = []

    columns = [
        "age",
        "absences",
        "G1",
        "G2",
        "G3"
    ]

    for column in columns:

        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = df[
            (df[column] < lower_bound) |
            (df[column] > upper_bound)
        ]

        results.append({
            "Variable": column,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "Lower Bound": lower_bound,
            "Upper Bound": upper_bound,
            "Outlier Count": len(outliers),
            "Outlier Percentage": round(
                len(outliers) / len(df) * 100, 2
            )
        })

    return pd.DataFrame(results)


# 2. Group-by and aggregation analysis

def create_group_summary(df, column):

    summary = df.groupby(column)["G3"].agg(
        Student_Count="count",
        Average_Grade="mean",
        Median_Grade="median",
        Standard_Deviation="std",
        Minimum_Grade="min",
        Maximum_Grade="max"
    )

    pass_rates = df.groupby(column)["G3"].apply(
        lambda grades: (grades >= 10).mean() * 100
    )

    summary["Pass_Rate_Percentage"] = pass_rates

    margin = stats.t.ppf(0.975, summary["Student_Count"] - 1) * summary["Standard_Deviation"] / np.sqrt(summary["Student_Count"])
    summary["CI_Lower"] = summary["Average_Grade"] - margin
    summary["CI_Upper"] = summary["Average_Grade"] + margin
    return summary.round(3).reset_index()


# 3. Generate group analyses

def generate_group_analyses(df):

    return {
        "Study Time": create_group_summary(
            df, "studytime"
        ),

        "Previous Failures": create_group_summary(
            df, "failures"
        ),

        "Gender": create_group_summary(
            df, "sex"
        ),

        "School": create_group_summary(
            df, "school"
        ),

        "Internet Access": create_group_summary(
            df, "internet"
        ),

        "Mother's Education": create_group_summary(
            df, "Medu"
        ),

        "Father's Education": create_group_summary(
            df, "Fedu"
        ),

        "Family Support": create_group_summary(
            df, "famsup"
        )
    }


# 4. Formal statistical hypothesis testing

def perform_hypothesis_tests(df, alpha=0.05):

    results = []

    def add_result(
        hypothesis,
        test_name,
        null_hypothesis,
        alternative_hypothesis,
        statistic,
        p_value,
        justification
    ):

        if not np.isfinite(p_value):

            decision = "Test inconclusive"

        elif p_value < alpha:

            decision = "Reject H0"

        else:

            decision = "Fail to reject H0"

        results.append({
            "Hypothesis": hypothesis,
            "Statistical Test": test_name,
            "Null Hypothesis (H0)": null_hypothesis,
            "Alternative Hypothesis (H1)": alternative_hypothesis,
            "Test Statistic": statistic,
            "P-Value": p_value,
            "Significance Level": alpha,
            "Decision": decision,
            "Test Justification": justification
        })


    # H1: Study time

    study_groups = [
        group["G3"].dropna().values
        for _, group in df.groupby("studytime")
    ]

    statistic, p_value = stats.f_oneway(
        *study_groups
    )

    add_result(
        "H1: Study Time",
        "One-Way ANOVA",
        "Mean final grades are equal across study time groups.",
        "At least one study time group has a different mean final grade.",
        statistic,
        p_value,
        "One-way ANOVA compares mean final grades across "
        "four study time categories. It assumes independent "
        "observations, approximately normal within-group "
        "residuals, and equal population variances."
    )


    # H2: Absences

    paired_data = df[
        ["absences", "G3"]
    ].dropna()

    statistic, p_value = stats.pearsonr(
        paired_data["absences"],
        paired_data["G3"]
    )

    add_result(
        "H2: Absences",
        "Pearson Correlation Test",
        "There is no linear correlation between absences and final grades.",
        "There is a linear correlation between absences and final grades.",
        statistic,
        p_value,
        "Pearson correlation measures the strength and "
        "direction of a linear relationship between "
        "two numerical variables. Independence, linearity, "
        "distributional assumptions, and influential "
        "outliers should be considered."
    )


    # H3: Previous academic failures

    failure_groups = [
        group["G3"].dropna().values
        for _, group in df.groupby("failures")
    ]

    statistic, p_value = stats.kruskal(
        *failure_groups
    )

    add_result(
        "H3: Previous Failures",
        "Kruskal-Wallis Test",
        "Final grade distributions are equal across failure groups.",
        "At least one failure group has a different final grade distribution.",
        statistic,
        p_value,
        "The Kruskal-Wallis test compares multiple "
        "independent groups using ranks without requiring "
        "normally distributed grades. It is suitable for "
        "failure groups with unequal sample sizes. "
        "Observations must be independent."
    )


    # H4: Gender

    female_grades = df.loc[
        df["sex"] == "F", "G3"
    ].dropna()

    male_grades = df.loc[
        df["sex"] == "M", "G3"
    ].dropna()

    statistic, p_value = stats.ttest_ind(
        female_grades,
        male_grades,
        equal_var=False
    )

    add_result(
        "H4: Gender",
        "Welch's Independent T-Test",
        "Mean final grades are equal between gender groups.",
        "Mean final grades differ between gender groups.",
        statistic,
        p_value,
        "Welch's t-test compares the mean final grades "
        "of two independent groups without requiring "
        "equal population variances. Independence and "
        "the sampling distribution of the means should "
        "be considered."
    )


    # H5: Internet access

    internet_yes = df.loc[
        df["internet"] == "yes", "G3"
    ].dropna()

    internet_no = df.loc[
        df["internet"] == "no", "G3"
    ].dropna()

    statistic, p_value = stats.ttest_ind(
        internet_yes,
        internet_no,
        equal_var=False
    )

    add_result(
        "H5: Internet Access",
        "Welch's Independent T-Test",
        "Mean final grades are equal regardless of internet access.",
        "Mean final grades differ based on internet access.",
        statistic,
        p_value,
        "Welch's t-test compares students with and "
        "without internet access while allowing unequal "
        "group variances and sample sizes."
    )


    # H6: Family educational support

    family_yes = df.loc[
        df["famsup"] == "yes", "G3"
    ].dropna()

    family_no = df.loc[
        df["famsup"] == "no", "G3"
    ].dropna()

    statistic, p_value = stats.ttest_ind(
        family_yes,
        family_no,
        equal_var=False
    )

    add_result(
        "H6: Family Support",
        "Welch's Independent T-Test",
        "Mean final grades are equal regardless of family educational support.",
        "Mean final grades differ based on family educational support.",
        statistic,
        p_value,
        "Welch's t-test compares mean final grades "
        "between students who receive family educational "
        "support and those who do not, without assuming "
        "equal population variances. This analysis also "
        "addresses the instructor's project proposal feedback."
    )

    return pd.DataFrame(results)


# 5. Independent verification of AI-generated statistics

def verify_dataset_statistics(df):

    return {

        "Total Students": len(df),

        "Average Final Grade": df["G3"].mean(),

        "Pass Rate": (
            df["G3"] >= 10
        ).mean() * 100,

        "Average Absences": df["absences"].mean(),

        "Study Time Correlation": df[
            "studytime"
        ].corr(df["G3"]),

        "Absences Correlation": df[
            "absences"
        ].corr(df["G3"]),

        "Failures Correlation": df[
            "failures"
        ].corr(df["G3"]),

        "G1 Correlation": df[
            "G1"
        ].corr(df["G3"]),

        "G2 Correlation": df[
            "G2"
        ].corr(df["G3"]),

        "Mother's Education Correlation": df[
            "Medu"
        ].corr(df["G3"]),

        "Father's Education Correlation": df[
            "Fedu"
        ].corr(df["G3"]),

        "Students With Family Support": (
            df["famsup"] == "yes"
        ).sum(),

        "Students Without Family Support": (
            df["famsup"] == "no"
        ).sum(),

        "Average Grade With Family Support": df.loc[
            df["famsup"] == "yes", "G3"
        ].mean(),

        "Average Grade Without Family Support": df.loc[
            df["famsup"] == "no", "G3"
        ].mean(),

        "Pass Rate With Family Support": (
            df.loc[
                df["famsup"] == "yes", "G3"
            ] >= 10
        ).mean() * 100,

        "Pass Rate Without Family Support": (
            df.loc[
                df["famsup"] == "no", "G3"
            ] >= 10
        ).mean() * 100
    }

def statistical_diagnostics(df):
    groups = [g.G3.dropna().to_numpy() for _, g in df.groupby("studytime")]
    failures = [g.G3.dropna().to_numpy() for _, g in df.groupby("failures")]
    rows = []
    def add(label, result):
        rows.append({"Diagnostic": label, "Statistic": result.statistic, "P-Value": result.pvalue})
    add("Study time: Levene (median centered)", stats.levene(*groups, center="median"))
    for i, g in enumerate(groups, 1):
        add(f"Study time group {i}: Shapiro-Wilk", stats.shapiro(g))
    add("Study time: Kruskal-Wallis sensitivity", stats.kruskal(*groups))
    add("Absences: Spearman sensitivity", stats.spearmanr(df.absences, df.G3))
    for column in ["sex", "internet", "famsup", "failures"]:
        for label, g in df.groupby(column):
            add(f"{column}={label}: Shapiro-Wilk", stats.shapiro(g.G3.dropna()))
    return pd.DataFrame(rows)


def calculate_effect_sizes(df):
    groups = [g.G3.to_numpy() for _, g in df.groupby("studytime")]
    total = df.G3.to_numpy()
    eta = sum(len(g)*(g.mean()-total.mean())**2 for g in groups)/sum((total-total.mean())**2)
    failures = [g.G3.to_numpy() for _, g in df.groupby("failures")]
    h = stats.kruskal(*failures).statistic
    rows = [("H1: Study Time", "Eta squared", eta), ("H2: Absences", "Pearson r", df.absences.corr(df.G3)), ("H3: Previous Failures", "Rank epsilon squared (H/(n-1))", h/(len(df)-1))]
    for label, col, a, b in [("H4: Gender", "sex", "F", "M"), ("H5: Internet Access", "internet", "yes", "no"), ("H6: Family Support", "famsup", "yes", "no")]:
        x, y = df.loc[df[col]==a,"G3"], df.loc[df[col]==b,"G3"]
        pooled = np.sqrt(((len(x)-1)*x.var()+(len(y)-1)*y.var())/(len(x)+len(y)-2))
        rows.append((label, f"Cohen d ({a} minus {b})", (x.mean()-y.mean())/pooled))
    return pd.DataFrame(rows, columns=["Hypothesis", "Effect Size Measure", "Effect Size"])
