from langchain_google_genai import ChatGoogleGenerativeAI


def generate_dataset_context(df):

    correlations = (
        df.select_dtypes(include="number")
        .corr()["G3"]
        .drop("G3")
        .sort_values(ascending=False)
    )

    study_results = df.groupby("studytime")["G3"].agg(
        ["mean", "count"]
    )

    performance_counts = df["performance"].value_counts()

    failure_results = df.groupby("failures")["G3"].agg(
        ["mean", "count"]
    )

    from statistical_analysis import generate_group_analyses, perform_hypothesis_tests
    groups = generate_group_analyses(df)
    tests = perform_hypothesis_tests(df)
    tests["Adjusted P-Value"] = (tests["P-Value"] * len(tests)).clip(upper=1)
    context = f"""
    Dataset: Student Academic Performance
    Subject: Portuguese Language

    Total students: {len(df)}
    Average final grade: {df["G3"].mean():.2f}
    Pass rate: {(df["G3"] >= 10).mean() * 100:.2f}%
    Average absences: {df["absences"].mean():.2f}

    Descriptive statistics:
    {df.describe().round(3).to_string()}

    Correlations with final grade:
    {correlations.round(4).to_string()}

    Study time and average final grade:
    {study_results.round(3).to_string()}

    Previous failures and final grade:
    {failure_results.round(3).to_string()}

    Academic performance categories:
    {performance_counts.to_string()}

    Family support, gender and internet group statistics:
    {groups['Family Support'].to_string(index=False)}
    {groups['Gender'].to_string(index=False)}
    {groups['Internet Access'].to_string(index=False)}
    Six hypothesis tests (Bonferroni adjusted p-values):
    {tests[['Hypothesis','P-Value','Adjusted P-Value']].to_string(index=False)}
    Grade definitions (valid scale 0–20, observed ranges may differ):
    G1 = First period grade
    G2 = Second period grade
    G3 = Final grade

    Study time categories:
    1 = Less than 2 hours per week
    2 = 2 to 5 hours per week
    3 = 5 to 10 hours per week
    4 = More than 10 hours per week
    """

    return context


def ask_research_assistant(df, question, model):

    context = generate_dataset_context(df)

    llm = ChatGoogleGenerativeAI(
        model=model,
        timeout=60,
        max_retries=0
    )

    research_prompt = f"""
    You are an AI research assistant for a student
    academic performance data science project.

    Use the following dataset statistics as evidence:

    {context}

    Research question:
    {question}

    Instructions:
    - Base your findings on the provided statistics.
    - Include relevant numerical evidence.
    - Do not invent statistics or results.
    - Do not claim assumptions were checked or models validated unless results are supplied.
    - Distinguish non-significance from evidence of no effect.
    - Explain findings in clear academic language.
    - Distinguish correlation from causation.
    - Mention relevant limitations.
    - If the dataset cannot answer a question,
      clearly explain why.
    - Distinguish general knowledge from dataset findings.
    """

    response = llm.invoke(research_prompt)

    return response.text