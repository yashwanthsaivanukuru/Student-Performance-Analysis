from pathlib import Path
import pandas as pd
import streamlit as st


@st.cache_data
def load_data():
    data_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "student-por.csv"
    )

    df = pd.read_csv(data_path, sep=";")

    return df