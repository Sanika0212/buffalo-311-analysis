# Buffalo 311: Urban Service Delivery Efficiency & Equity Analysis

## Overview
Analysis of Buffalo's 311 service request data (2008–present) to uncover patterns in response times, service equity across neighborhoods, and seasonal demand trends. This project uses two datasets from the Buffalo Open Data Portal covering 1.2M+ non-emergency service requests.

**Course:** EAS 587 — Spring 2026  
**Phase:** 1 — Data Acquisition, Cleaning & EDA

## Research Questions & Key Findings

### 1. How have 311 request volumes and types shifted over 16 years?
- **Volume Trend:** Requests grew from ~60,000/year (2009-2013) to a peak of **99,548 in 2022**, then settled to ~83,000 in 2023
- **Top Issues:** Housing Violations and Totes Replace remain consistently dominant; sanitation issues (garbage, snow) vary seasonally

![Temporal Trends](outputs/eda_temporal_trends.png)
![Top Request Types](outputs/eda_request_types.png)

### 2. Which neighborhoods experience the slowest response times?
| Slowest | Median Hours | Fastest | Median Hours |
|---------|--------------|---------|--------------|
| Schiller Park | 144.7 (~6 days) | Central | 58.6 (~2.4 days) |
| Kensington-Bailey | 142.0 | Allentown | 94.7 |
| Kenfield | 141.8 | Lower West Side | 94.6 |

**Equity Finding:** Commercial/affluent areas receive service ~3x faster than East Side residential neighborhoods

![Response Time Analysis](outputs/eda_response_time.png)
![Neighborhood Map](outputs/eda_neighborhood_map.png)

### 3. Can we identify seasonal patterns for proactive resource allocation?
| Season | Peak Issues | Recommendation |
|--------|-------------|----------------|
| Winter (Jan) | Snow Plowing | Prep snow crews & tote logistics |
| Spring (Apr) | Potholes | Staff pothole repair crews |
| Summer (Jul) | Housing Violations, Garbage | Housing inspectors + sanitation |
| Fall (Oct) | Streetlights | Lighting maintenance crews |

![Seasonal Heatmap](outputs/eda_seasonal_heatmap.png)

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

### Visualizations (20+ figures)
| Category | Outputs |
|----------|---------|
| **Temporal** | Seasonal heatmap, YoY comparison, Weekday/weekend, Time series decomposition |
| **Categorical** | Request types distribution, Status analysis, Department breakdown, Top growing types |
| **Geographic** | Neighborhood map, Council district analysis, Police district heatmap, Zipcode analysis |
| **Response Time** | Distribution analysis, By request type (boxplot), Outlier detection, Percentile breakdown |
| **Statistical** | Chi-square (Status × District), Kruskal-Wallis (Response × Neighborhood) |
| **Planning** | Workload variance analysis, High-level category mapping |

### Data Quality
- JSON quality report: `data/processed/cleaning_quality_report.json`
- 17 cleaning operations with full audit trail

## Repository Structure
```
project-repo/
├── README.md
├── requirements.txt
├── TEAM_GUIDE.md             # Phase 1 deliverables checklist
├── data/
│   ├── raw/                  # Original data (not committed — see download)
│   └── processed/
│       ├── 311_cleaned.csv   # Cleaned dataset (1.1M rows)
│       └── cleaning_quality_report.json  # Audit trail
├── src/
│   ├── data_collection.py    # Data download and merging
│   ├── data_cleaning.py      # 17 cleaning operations with tqdm progress
│   ├── eda.py                # Main EDA orchestrator
│   ├── eda_core.py           # Shared utilities, statistical tests
│   ├── eda_temporal.py       # Time-based analysis
│   ├── eda_categorical.py    # Type/status analysis
│   └── eda_geographic.py     # Location/response time analysis
└── outputs/                  # 30+ PNG figures and CSV tables
```

## Key Statistics
| Metric | Value |
|--------|-------|
| Total Records | 1,129,274 |
| Date Range | July 2008 – May 2024 |
| Request Types | 223 |
| Neighborhoods | 36 |
| Resolution Rate | 99.4% |
| Median Response Time | 4.8 days |
| Memory Optimized | 56% reduction via categorical dtypes |

## Team Members
- **Vaishak** — [@Gustav-Proxi](https://github.com/Gustav-Proxi)
- **Hariharaa** — [@Hariharaa13](https://github.com/Hariharaa13)
- **Rohan Marar** — [@Rohan5manza](https://github.com/Rohan5manza)
- **Sanika Najan** — [@Sanika0212](https://github.com/Sanika0212)

## Sample Visualizations

### Time Series Decomposition
![Time Series Decomposition](outputs/eda_time_series_decomposition.png)

### Council District Analysis
![Council District](outputs/eda_council_district_analysis.png)

### Year-over-Year Comparison
![YoY Comparison](outputs/eda_yoy_comparison.png)

### Response Time by Request Type
![Response Time by Type](outputs/eda_response_time_by_type.png)

## Reproducibility
This pipeline has been verified to run in a fresh Python environment on a teammate's machine. See requirements.txt for all dependencies.
