# German Labour Market Intelligence

**An end-to-end labour market analytics dashboard and local retrieval-augmented generation (RAG) research assistant.**

This portfolio project combines historical German unemployment statistics with official labour market reports and forecasts. It demonstrates data cleaning and validation, SQL analytics, interactive visualization, document retrieval, local language-model inference and systematic evaluation. The application is designed to support exploratory research, not to predict individual employment outcomes or replace official statistics.

## Overview

The application offers two complementary ways to explore the German labour market:

- **Labour Market Analytics:** explore monthly unemployment statistics, compare federal states, analyze year-over-year changes, and download filtered data.

![Labour Market Analytics](screenshots/dashboard.PNG)


- **AI Research Assistant:** ask questions in English or German about the indexed reports. Supported annual numerical questions use direct lookups in validated IAB forecast tables; explanatory questions use hybrid document retrieval followed by local LLM generation.

![AI Research Assistant](screenshots/rag_assistant.PNG)

## Data and scope

The historical dataset is a snapshot of the Bundesagentur für Arbeit's monthly unemployment time series.

| Indicator | Dataset snapshot |
|---|---:|
| Observation period | January 1991 – November 2026 |
| Observed months | 431 |
| Geographic regions | 19 (16 federal states, Germany, West and East Germany) |
| Cleaned records | 8,189 |
| Duplicate region-month keys | 0 |
| Missing all-civilian unemployment rates | 1,284 (preserved, not imputed) |
| Indexed PDF reports | 6 |
| Indexed text chunks | 309 |
| Structured national forecast-table records | 8 years (2020–2027) |
| Structured regional forecast-table records | 19 regions (2026–2027 forecasts) |

The dataset contains registered unemployment counts and two measures of unemployment rates. Monthly counts are not seasonally adjusted. National and regional aggregates are never added to federal-state totals, and forecasts are kept separate from historical observations.


## Architecture

```mermaid
flowchart TD
    A[Official BA Excel dataset] --> B[Cleaning and validation]
    B --> C[Processed CSV]
    C --> D[(MySQL)]
    D --> E[Streamlit and Plotly dashboard]

    F[BA and IAB PDF reports] --> G[Text extraction and chunking]
    G --> H[Qwen3 embeddings]
    H --> I[(ChromaDB)]
    I --> J[Hybrid retrieval]
    J --> K[Local Qwen2.5 LLM]

    F --> L[Validated table extraction]
    L --> M[Forecast CSVs]
    M --> N[Structured numerical lookup]

    K --> O[Research assistant]
    N --> O
    O --> E
```


### Retrieval approach

1. Extract and index passages from six official reports using `qwen3-embedding:0.6b` (1,024-dimensional embeddings).
2. Route supported annual numerical questions to the structured national or regional forecast tables, without LLM generation.
3. For other questions, rank retrieved passages using cosine similarity, BM25 keyword relevance and weighted reciprocal rank fusion, with soft report-year preferences.
4. Split supported compound questions so historical explanations and forecasts can be handled independently.
5. Generate narrative answers using `qwen2.5:3b` with retrieved evidence, or abstain when no document meets the experimental similarity threshold.
6. Display source titles, page numbers, original PDF links and the applicable retrieval method.

The structured route is limited to the extracted table layouts, covered years and recognized question patterns. Regional forecasts provide unemployment counts and projected growth in counts, not regional unemployment rates.

## Technology stack

| Component | Technology |
|---|---|
| Programming and processing | Python 3.11, Pandas, NumPy |
| Database and SQL | MySQL 8.0, SQLAlchemy, PyMySQL |
| PDF extraction | PyPDF |
| Embeddings | Qwen3 Embedding 0.6B |
| Vector storage | ChromaDB |
| Keyword retrieval | BM25 (implemented in Python) |
| Local LLM | Qwen2.5 3B via Ollama |
| Dashboard | Streamlit, Plotly |
| Version control | Git |

The project was developed on a Windows 10 laptop with an Intel Core i5-6440HQ processor and 16 GB RAM. Both Ollama models were run locally on CPU; no paid LLM API is required.

## Evaluation

A 14-question project-specific evaluation was executed on the development machine. It includes previously tested regression questions and additional questions.

| Evaluation category | Result |
|---|---:|
| Numerical expected-value, method and source checks | 9/9 passed |
| Out-of-domain rejection checks | 2/2 passed |
| Explanatory and compound questions | 3/3 passed automated checks; manually reviewed |
| Technical errors | 0 |
| Average structured numerical response time | 0.007 s (9 questions) |
| Average hybrid explanatory response time | 72.56 s (2 questions) |
| Mean response time across all 14 questions | 11.205 s |
| Median response time across all 14 questions | 0.007 s |

The manually reviewed explanations were mostly consistent with their underlying reports, but occasionally omitted inline citations and used imprecise terminology. For example, a historical low in newly reported vacancies was described as a historical low in new hires. All three narrative responses lacked inline citations; this remains a limitation, even when relevant evidence is displayed separately.

These are results from one small, mixed-workload run, not a standardized benchmark, a comprehensive accuracy measurement, or an inference-speed guarantee. The numerical results are expected-value checks against selected table entries and must not be interpreted as 100% overall RAG accuracy. Response times depend on hardware, model state and question type.

- [Detailed evaluation results](evaluation/rag_evaluation_results.csv)
- [Evaluation summary](evaluation/rag_evaluation_summary.json)

## Project structure

```text
German_Labour_Market_RAG/
├── data/
│   ├── raw/                         # Original Excel data (local)
│   ├── processed/                   # Validated CSVs and quality report
│   ├── reports/                     # Original PDF reports (local)
│   └── chroma/                      # Generated vector store (local)
├── evaluation/
│   ├── rag_evaluation_results.csv
│   └── rag_evaluation_summary.json
├── sql/
│   ├── 01_create_database.sql
│   └── 02_exploratory_data_analysis.sql
├── src/
│   ├── data_cleaning.py
│   ├── load_database.py
│   ├── extract_forecast_tables.py
│   ├── build_vector_db.py
│   ├── rag_assistant.py
│   └── evaluate_rag.py
├── app.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and usage

### Prerequisites

- Python 3.11 (a Conda environment is recommended)
- MySQL Server 8.0 and the MySQL command-line client
- Ollama installed and running locally
- Git

The commands below assume Windows PowerShell, with the terminal open in the repository root.

### 1. Set up Python

```powershell
conda create -n labour-rag python=3.11 -y
conda activate labour-rag
python -m pip install -r requirements.txt
```

### 2. Download the local Ollama models

```powershell
ollama pull qwen2.5:3b
ollama pull qwen3-embedding:0.6b
ollama list
```

### 3. Configure MySQL

Copy the configuration template:

```powershell
Copy-Item .env.example .env
```

Edit `.env` with the credentials for your local MySQL server. The template uses the `root` account as a local-development example; use an appropriately restricted MySQL account for deployment. Do not commit `.env` or real credentials.

Create the database and table:

```powershell
mysql -u root -p
```

At the MySQL prompt, run:

```sql
SOURCE sql/01_create_database.sql;
EXIT;
```

### 4. Obtain the data

Create the source directories if they are absent:

```powershell
New-Item -ItemType Directory -Force -Path data/raw, data/reports
```

Download the Excel time series from the [BA time-series portal](https://statistik.arbeitsagentur.de/DE/Navigation/Statistiken/Fachstatistiken/Arbeitsuche-Arbeitslosigkeit-Unterbeschaeftigung/Produkte/Zeitreihen-Arbeitslose-Arbeitsuchende-Arbeitslosenquoten/Zeitreihen-Arbeitslose-Arbeitsuchende-Arbeitslosenquoten-Nav.html). Select the product containing monthly unemployment statistics from 1991 for Germany, West/East and federal states. Save the workbook as `data/raw/zr-alo-bl-dwolr-0-xlsx.xlsx`.

The original evaluation used the November 2026 data snapshot (worksheet `1.1`). A newer workbook may contain revised values or additional months and therefore produce different results.

Place the six reports listed under **Data sources** in `data/reports/`, preserving their filenames.

### 5. Prepare the data and vector database

```powershell
python src/data_cleaning.py
python src/load_database.py
python src/extract_forecast_tables.py
python src/build_vector_db.py
```

The processing scripts only need to be rerun when the source data changes or generated files need to be rebuilt. The vector database is generated locally rather than tracked in Git.

To run the exploratory SQL queries, open MySQL and execute:

```sql
SOURCE sql/02_exploratory_data_analysis.sql;
```

### 6. Run the application

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

Alternatively, launch the terminal research assistant:

```powershell
python src/rag_assistant.py
```

Example questions:

- What does the IAB forecast for unemployment in Germany in 2027?
- Why did unemployment increase in Germany in 2025?
- What is the unemployment forecast for Bavaria in 2027?
- Wie hoch wird die Arbeitslosenquote in Deutschland 2027 sein?

### 7. Run the evaluation

```powershell
python src/evaluate_rag.py
```

The script writes CSV and JSON files to `evaluation/`. Narrative answers flagged `REVIEW` still require manual factual verification. Rerunning the evaluator overwrites the local evaluation outputs.

## Data sources

The data originates from the **Statistik der Bundesagentur für Arbeit (BA)** and the **Institut für Arbeitsmarkt- und Berufsforschung (IAB)**.

| Publisher | Report / source | Local filename |
|---|---|---|
| BA | [Monthly unemployment time series](https://statistik.arbeitsagentur.de/DE/Navigation/Statistiken/Fachstatistiken/Arbeitsuche-Arbeitslosigkeit-Unterbeschaeftigung/Produkte/Zeitreihen-Arbeitslose-Arbeitsuchende-Arbeitslosenquoten/Zeitreihen-Arbeitslose-Arbeitsuchende-Arbeitslosenquoten-Nav.html) | `zr-alo-bl-dwolr-0-xlsx.xlsx` |
| BA | [December 2024 labour market report](https://statistik.arbeitsagentur.de/Statistikdaten/Detail/202412/arbeitsmarktberichte/monatsbericht-monatsbericht/monatsbericht-d-0-202412-pdf.pdf?__blob=publicationFile) | `monatsbericht-d-0-202412-pdf.pdf` |
| BA | [December 2025 labour market report](https://statistik.arbeitsagentur.de/Statistikdaten/Detail/202512/arbeitsmarktberichte/monatsbericht-monatsbericht/monatsbericht-d-0-202512-pdf.pdf?__blob=publicationFile) | `monatsbericht-d-0-202512-pdf.pdf` |
| BA | [October 2026 labour market report](https://statistik.arbeitsagentur.de/Statistikdaten/Detail/202610/arbeitsmarktberichte/monatsbericht-monatsbericht/monatsbericht-d-0-202610-pdf.pdf?__blob=publicationFile) | `monatsbericht-d-0-202610-pdf.pdf` |
| IAB | [Regional labour market forecast 2025](https://doku.iab.de/kurzber/2025/kb2025-04.pdf) | `kb2025-04.pdf` |
| IAB | [German labour market forecast 2027](https://doku.iab.de/kurzber/2026/kb2026-17.pdf) | `kb2026-17.pdf` |
| IAB | [Regional labour market forecasts, September 2026](https://doku.iab.de/arbeitsmarktdaten/Regionale_Arbeitsmarktprognosen_2602.pdf) | `Regionale_Arbeitsmarktprognosen_2602.pdf` |

## Limitations and future work

- The historical snapshot is not a live feed. Source publications may be revised, and methodological changes can affect comparability over time.
- PDF extraction and structured routing are specific to supported reports and question patterns. The assistant does not execute natural-language SQL queries against the historical MySQL database.
- Cosine similarity indicates retrieval relevance, not factual accuracy. The `0.55` threshold is experimental and needs validation on a larger independent set.
- The 3B local language model can omit inline citations or introduce factual and terminology errors. Verify material claims directly in the linked reports.
- CPU-based narrative generation is substantially slower than structured lookups. Further work could include citation validation, broader evaluation, more robust compound-question handling and improved table extraction.

## Data and third-party material

Official statistics, source reports and model weights belong to their respective publishers or rights holders and remain subject to their own terms. Obtain source documents from the publishers and verify the applicable reuse conditions before redistributing source or derived datasets. The application code is separate from the third-party source material.

## Data Attribution

- Historical statistics: Statistik der Bundesagentur für Arbeit
  (https://statistik.arbeitsagentur.de/).
- National forecast table: IAB-Kurzbericht 17/2026,
  DOI: 10.48720/IAB.KB.2617.
- Regional forecast table: Regionale Arbeitsmarktprognosen
  September 2026, DOI: 10.48720/IAB.RA.262.

The extracted IAB forecast tables are provided under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The original tables were transformed into structured CSV files.
The MIT license applies to the project's source code.
