import pandas as pd
import streamlit as st


@st.cache_data
def clean_data(df):
    df = df.copy()

    # Standardize column names
    df.columns = df.columns.str.strip()

    # Remove extra spaces from categorical values
    for column in df.select_dtypes(include=["object", "string"]).columns:
        df[column] = df[column].str.strip()

    # Check data quality
    cleaning_report = {
        "Total Records": len(df),
        "Missing Values": int(df.isnull().sum().sum()),
        "Duplicate Records": int(df.duplicated().sum()),
        "Invalid Grades": int(
            (~df[["G1", "G2", "G3"]]
             .apply(lambda col: col.between(0, 20)))
            .any(axis=1).sum()
        )
    }

    # Create academic performance categories
    df["performance"] = pd.cut(
        df["G3"],
        bins=[-1, 9, 13, 16, 20],
        labels=["Fail", "Average", "Good", "Excellent"]
    )

    return df, cleaning_report