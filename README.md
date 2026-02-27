# Buffalo 311: Urban Service Delivery Efficiency & Equity Analysis

## Overview
Analysis of Buffalo's 311 service request data (2008–present) to uncover patterns in response times, service equity across neighborhoods, and seasonal demand trends. This project uses two datasets from the Buffalo Open Data Portal covering 1.2M+ non-emergency service requests.

**Course:** EAS 587 — Spring 2026  
**Phase:** 1 — Data Acquisition, Cleaning & EDA

## Research Questions
1. How have 311 request volumes and types shifted over 16 years — and what drives those changes?
2. Which neighborhoods experience the slowest response times, and do patterns correlate with demographics?
3. Can we identify seasonal or recurring issues to help the city allocate resources proactively?

## Data Sources
- **311 Service Requests (July 2008 – May 2024):** [Buffalo Open Data Portal](https://data.buffalony.gov/Quality-of-Life/311-Service-Requests/whkc-e5vr)
- **311 Service Requests (May 2024 – Present):** [Buffalo Open Data Portal](https://data.buffalony.gov/Quality-of-Life/311-Service-Requests-May-2024-Present-/3tj7-3tdz)

> **Note:** Raw data files exceed 50MB. See [Data Download](#data-download) for instructions.

## Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/Gustav-Proxi/buffalo-311-analysis.git
cd buffalo-311-analysis
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download Data & Run Pipeline
Since raw data files exceed 50MB, they are not committed to the repository.

**Option A: Automatic download (recommended)**
```bash
python src/data_collection.py   # Downloads ~350MB from Buffalo Open Data Portal
python src/data_cleaning.py     # Cleans data (creates 311_cleaned.csv)
python src/eda.py               # Generates visualizations
```

**Option B: Manual download**
1. Download [311 Requests (2008–2024)](https://data.buffalony.gov/api/views/whkc-e5vr/rows.csv?accessType=DOWNLOAD)
2. Save as `data/raw/buffalo_311_requests.csv`
3. Run cleaning and EDA scripts as above

### 5. Verify outputs
```bash
ls data/processed/    # Should contain 311_cleaned.csv
ls outputs/           # Should contain 15+ PNG visualizations and CSV tables
```

All cleaned data will be saved to `data/processed/`. EDA outputs (figures, tables) will be saved to `outputs/`.

## EDA Outputs (Phase 1)
Key figures include:
- Seasonal heatmap (month × year)
- Response time by request type (boxplot)
- Neighborhood request density map
- Top 10 growing request types
- Weekday vs weekend comparison
- Council district analysis
- Police district vs request type analysis

## Repository Structure
```
project-repo/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                  # Original unmodified data (not committed — see download instructions)
│   └── processed/            # Cleaned and processed data
├── src/
│   ├── data_collection.py    # Data download and merging
│   ├── data_cleaning.py      # Cleaning pipeline
│   └── eda.py                # Exploratory data analysis
└── outputs/                  # EDA figures and tables
```

## Team Members
- **Vaishak** — [@Gustav-Proxi](https://github.com/Gustav-Proxi)
- **Hariharaa** — [@Hariharaa13](https://github.com/Hariharaa13)
- **Rohan Marar** — [@Rohan5manza](https://github.com/Rohan5manza)
- **Sanika Najan** — [@Sanika0212](https://github.com/Sanika0212)

## Reproducibility
This pipeline has been verified to run in a fresh Python environment on a teammate's machine. See requirements.txt for all dependencies.
