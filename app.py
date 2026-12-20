import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from dotenv import load_dotenv
from sqlalchemy import create_engine, URL, text
from src.rag_assistant import ask_question


# ==================================================
# Application configuration
# ==================================================

ROOT = Path(__file__).resolve().parent

load_dotenv(ROOT / ".env", interpolate=False)

st.set_page_config(
    page_title="German Labour Market Intelligence",
    page_icon="📊",
    layout="wide",
)

RATE = "unemployment_rate_all_civilian_pct"
COUNT = "unemployed_count"

METRIC_LABELS = {
    RATE: "Unemployment rate (%)",
    COUNT: "Registered unemployed persons",
}


# ==================================================
# MySQL data connection
# ==================================================

@st.cache_data(ttl=300)
def load_data():

    connection_url = URL.create(
        drivername="mysql+pymysql",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT", "3306")),
        database=os.getenv("DB_NAME"),
        query={"charset": "utf8mb4"},
    )

    engine = create_engine(connection_url)

    query = text("""
        SELECT
            report_month,
            region,
            region_type,
            unemployed_count,
            unemployment_rate_all_civilian_pct,
            unemployment_rate_dependent_civilian_pct
        FROM unemployment_monthly
        ORDER BY report_month, region
    """)

    try:

        with engine.connect() as conn:
            df = pd.read_sql_query(query, conn)

    finally:
        engine.dispose()

    df["report_month"] = pd.to_datetime(df["report_month"])

    df[COUNT] = pd.to_numeric(df[COUNT])
    df[RATE] = pd.to_numeric(df[RATE])

    return df


# ==================================================
# Labour market analytics dashboard
# ==================================================

def show_dashboard():

    try:
        df = load_data()

    except Exception:
        st.error(
            "Unable to connect to MySQL. "
            "Check your database connection and .env file."
        )
        return

    if df.empty:
        st.warning("No data available.")
        return

    # Dashboard filters
    st.sidebar.header("Dashboard filters")

    first_year = int(df["report_month"].dt.year.min())
    last_year = int(df["report_month"].dt.year.max())

    start_year, end_year = st.sidebar.slider(
        "Reporting years",
        min_value=first_year,
        max_value=last_year,
        value=(2015, last_year),
    )

    selected_regions = st.sidebar.multiselect(
        "Regions for trend analysis",
        options=sorted(df["region"].unique()),
        default=["Deutschland", "Sachsen", "Berlin"],
    )

    selected_metric = st.sidebar.selectbox(
        "Analysis metric",
        options=[RATE, COUNT],
        format_func=lambda value: METRIC_LABELS[value],
    )

    filtered = df[
        df["report_month"].dt.year.between(
            start_year, end_year
        )
    ].copy()

    latest_month = filtered["report_month"].max()

    latest_data = filtered[
        filtered["report_month"] == latest_month
    ]

    national = latest_data[
        latest_data["region"] == "Deutschland"
    ].iloc[0]

    states = latest_data[
        latest_data["region_type"] == "state"
    ].copy()

    st.subheader(
        f"Labour market overview — {latest_month:%B %Y}"
    )

    # National year-over-year comparison
    previous_month = latest_month - pd.DateOffset(years=1)

    previous = df[
        (df["report_month"] == previous_month)
        & (df["region"] == "Deutschland")
    ]

    count_delta = None
    rate_delta = None

    if not previous.empty:

        previous = previous.iloc[0]

        if previous[COUNT] > 0:

            change = (
                (national[COUNT] - previous[COUNT])
                / previous[COUNT]
                * 100
            )

            count_delta = f"{change:+.2f}% YoY"

        if pd.notna(national[RATE]) and pd.notna(previous[RATE]):

            change = national[RATE] - previous[RATE]

            rate_delta = f"{change:+.1f} pp YoY"

    # Key performance indicators
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Registered unemployed",
        f"{national[COUNT]:,.0f}",
        delta=count_delta,
        delta_color="inverse",
    )

    col2.metric(
        "National unemployment rate",
        f"{national[RATE]:.1f}%"
        if pd.notna(national[RATE]) else "N/A",
        delta=rate_delta,
        delta_color="inverse",
    )

    valid_states = states.dropna(subset=[RATE])

    if not valid_states.empty:

        highest = valid_states.loc[
            valid_states[RATE].idxmax()
        ]

        lowest = valid_states.loc[
            valid_states[RATE].idxmin()
        ]

        col3.metric(
            f"Highest rate — {highest['region']}",
            f"{highest[RATE]:.1f}%",
        )

        col4.metric(
            f"Lowest rate — {lowest['region']}",
            f"{lowest[RATE]:.1f}%",
        )

    else:

        col3.metric("Highest state rate", "N/A")
        col4.metric("Lowest state rate", "N/A")

    st.divider()

    # --------------------------------------------------
    # Historical trend analysis
    # --------------------------------------------------

    st.subheader("Historical unemployment trends")

    trend = filtered[
        filtered["region"].isin(selected_regions)
    ].sort_values("report_month")

    if trend.empty:

        st.info("Select at least one region.")

    else:

        trend_chart = px.line(
            trend,
            x="report_month",
            y=selected_metric,
            color="region",
            labels={
                "report_month": "Reporting month",
                selected_metric: METRIC_LABELS[selected_metric],
                "region": "Region",
            },
            color_discrete_sequence=px.colors.qualitative.Safe,
        )

        trend_chart.update_layout(
            height=450,
            legend_title_text="",
            hovermode="x unified",
        )

        if selected_metric == RATE:
            trend_chart.update_yaxes(ticksuffix="%")

        st.plotly_chart(
            trend_chart,
            width="stretch",
        )

    # --------------------------------------------------
    # Federal state comparison
    # --------------------------------------------------

    st.subheader("Federal state comparison")

    ranking = states.dropna(
        subset=[selected_metric]
    ).sort_values(selected_metric, ascending=True)

    if not ranking.empty:

        ranking_chart = px.bar(
            ranking,
            x=selected_metric,
            y="region",
            orientation="h",
            text_auto=".1f" if selected_metric == RATE else ",.0f",
            color_discrete_sequence=["#336B87"],
            labels={
                selected_metric: METRIC_LABELS[selected_metric],
                "region": "Federal state",
            },
        )

        ranking_chart.update_layout(
            height=550,
            yaxis_title="",
        )

        if selected_metric == RATE:
            ranking_chart.update_xaxes(ticksuffix="%")

        st.plotly_chart(
            ranking_chart,
            width="stretch",
        )

    else:
        st.info("The selected metric is unavailable for this period.")

    # --------------------------------------------------
    # Year-over-year analysis
    # --------------------------------------------------

    st.subheader("Year-over-year unemployment change by state")

    previous_states = df[
        (df["report_month"] == previous_month)
        & (df["region_type"] == "state")
    ][["region", COUNT]]

    comparison = states[["region", COUNT]].merge(
        previous_states,
        on="region",
        suffixes=("_current", "_previous"),
    )

    comparison = comparison[
        comparison[f"{COUNT}_previous"] > 0
    ].copy()

    if not comparison.empty:

        comparison["yoy_change_pct"] = (
            (
                comparison[f"{COUNT}_current"]
                - comparison[f"{COUNT}_previous"]
            )
            / comparison[f"{COUNT}_previous"]
            * 100
        )

        comparison["direction"] = comparison[
            "yoy_change_pct"
        ].apply(
            lambda value: "Increase" if value > 0
            else "Decrease" if value < 0
            else "Unchanged"
        )

        comparison = comparison.sort_values("yoy_change_pct")

        yoy_chart = px.bar(
            comparison,
            x="yoy_change_pct",
            y="region",
            orientation="h",
            color="direction",
            text_auto=".2f",
            color_discrete_map={
                "Increase": "#C45B57",
                "Decrease": "#39856D",
                "Unchanged": "#9CA3AF",
            },
            labels={
                "yoy_change_pct": "Year-over-year change (%)",
                "region": "Federal state",
                "direction": "Change",
            },
        )

        yoy_chart.update_layout(
            height=550,
            yaxis_title="",
            yaxis={
                "categoryorder": "array",
                "categoryarray": comparison["region"].tolist(),
            },
        )

        yoy_chart.update_xaxes(ticksuffix="%")

        st.plotly_chart(
            yoy_chart,
            width="stretch",
        )

    else:
        st.info("Previous-year data is unavailable.")

    # --------------------------------------------------
    # Data preview and export
    # --------------------------------------------------

    st.subheader("Historical data")

    st.dataframe(
        filtered,
        hide_index=True,
        width="stretch",
    )

    st.download_button(
        label="Download filtered dataset",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="labour_market_filtered.csv",
        mime="text/csv",
    )

    st.caption(
        "Source: Statistik der Bundesagentur für Arbeit. "
        "Monthly registered unemployment, not seasonally adjusted."
    )


# ==================================================
# RAG research assistant
# ==================================================

def show_rag_assistant():

    st.subheader("AI research assistant")

    st.caption(
        "Ask about German labour market developments and forecasts. "
        "Supported numerical questions use verified forecast tables; "
        "other questions use hybrid retrieval over BA and IAB reports."
    )

    question = st.text_area(
        "Your question",
        placeholder=(
            "Why did unemployment increase in Germany in 2025?"
        ),
        height=100,
    )

    if st.button("Generate answer", type="primary"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner(
                    "Retrieving documents and generating an answer..."
                ):

                    answer, sources = ask_question(question)

                st.session_state["rag_result"] = {
                    "question": question,
                    "answer": answer,
                    "sources": sources,
                }

            except Exception:
                st.error(
                    "Unable to generate an answer. "
                    "Ensure Ollama is running and ChromaDB is available."
                )

    if "rag_result" in st.session_state:

        result = st.session_state["rag_result"]

        st.markdown("### Question")
        st.write(result["question"])

        st.markdown("### Answer")
        methods = {
            source.get("retrieval_method", "hybrid")
            for source in result["sources"]
        }
        if methods == {"structured_table"}:
            st.caption("Answer method: direct structured table lookup (no LLM generation).")
        elif methods == {"hybrid", "structured_table"}:
            st.caption("Answer method: structured table lookup and hybrid document retrieval.")
        elif methods:
            st.caption("Answer method: hybrid document retrieval and local LLM generation.")
        st.write(result["answer"])

        if result["sources"]:

            st.markdown("### Retrieved evidence")

            for source in result["sources"]:

                metadata = source["metadata"]

                with st.expander(
                    f"[{source['reference']}] "
                    f"{metadata['title']} — Page {metadata['page']}"
                ):

                    st.write(
                        f"Publisher: {metadata['publisher']}"
                    )

                    st.write(
                        f"Report period: {metadata['report_period']}"
                    )

                    if source.get("retrieval_method") == "structured_table":
                        st.write("Retrieval method: exact structured table lookup")
                    elif source.get("similarity") is not None:
                        st.write("Retrieval method: semantic + BM25 keyword search")
                        st.write(
                            f"Cosine similarity: {source['similarity']:.4f}"
                        )

                    st.write(source["text"])

                    st.markdown(
                        f"[Open source PDF]"
                        f"({metadata['url']}#page={metadata['page']})"
                    )

        else:

            st.info("No sufficiently relevant sources accepted.")

        if methods == {"structured_table"}:
            st.info(
                "Figures are read directly from the extracted IAB table. "
                "Forecasts are not observed statistics."
            )
        elif methods:
            st.warning(
                "LLM-generated explanations may contain factual or numerical "
                "errors. Verify important claims using the source reports."
            )


# ==================================================
# Data and methodology
# ==================================================

def show_methodology():

    st.subheader("Data sources")

    st.markdown("""
    - Bundesagentur für Arbeit: monthly unemployment statistics.
    - Bundesagentur für Arbeit: monthly and annual labour market reports.
    - IAB: national and regional labour market forecasts.
    """)

    st.subheader("Technical configuration")

    st.table(pd.DataFrame({
        "Component": [
            "Structured historical data",
            "Structured forecast data",
            "Data processing",
            "Vector database",
            "Document retrieval",
            "Embedding model",
            "Language model",
            "Visualization",
            "User interface",
        ],
        "Technology": [
            "MySQL",
            "Validated IAB forecast CSV tables",
            "Python and Pandas",
            "ChromaDB",
            "Cosine similarity + BM25 rank fusion",
            "Qwen3 Embedding 0.6B",
            "Qwen2.5 3B (local Ollama)",
            "Plotly",
            "Streamlit",
        ],
    }))

    st.subheader("Methodological limitations")

    st.markdown("""
    - Missing historical unemployment rates are not imputed.
    - National and regional aggregates are not added to state totals.
    - Historical methodological changes may affect comparability.
    - Forecasts are not treated as observed statistics.
    - Supported numerical questions are answered by exact lookups in validated IAB tables.
    - Table extraction and numerical routing are specific to the available annual forecast tables.
    - Regional forecast tables provide unemployment counts, not unemployment rates.
    - Other questions use semantic and BM25 keyword retrieval with year-aware ranking.
    - PDF extraction may lose formatting; the local language model may produce inaccurate explanations.
    - Cosine similarity measures retrieval relevance, not factual accuracy.
    - The 0.55 retrieval threshold is experimental and requires evaluation.
    - RAG answers use PDF reports and extracted forecast tables, not live SQL queries.
    """)


# ==================================================
# Main application
# ==================================================

st.title("German Labour Market Intelligence")

st.caption(
    "Historical labour market analytics and "
    "retrieval-augmented research"
)

dashboard_tab, rag_tab, methodology_tab = st.tabs([
    "Labour Market Analytics",
    "AI Research Assistant",
    "Data & Methodology",
])

with dashboard_tab:
    show_dashboard()

with rag_tab:
    show_rag_assistant()

with methodology_tab:
    show_methodology()