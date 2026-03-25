# Team Quick Start Guide - Buffalo 311 Project

## Getting Started (One Time Setup)
```bash
# Clone the repo
git clone https://github.com/Gustav-Proxi/buffalo-311-analysis.git
cd buffalo-311-analysis

# Install dependencies
pip install -r requirements.txt

# Download data (run once)
python src/data_collection.py

# Clean data
python src/data_cleaning.py

# Run EDA
python src/eda.py
```

---

## Phase 1 Deliverables Checklist (100 marks total)

### Report Deliverables - Google Doc (75 marks)

#### Workshop Slides [2 marks] - DUE FEB 20
- [x] Create 1-3 slides for workshop presentation
- [ ] Add team member names to slides
- [ ] Practice presentation

#### Problem Statement [15 marks]
**Context & Significance (8 marks):**
- [ ] Write background motivating objectives
- [ ] Add 3+ real-world examples where 311 issues impact stakeholders
- [ ] Quantify significance (cost, people affected, frequency)

**Impact & Use Cases (7 marks):**
- [ ] Define 4+ distinct use cases
- [ ] Identify target user group and benefit for each
- [ ] Explain how approach differs from existing solutions
- [ ] Discuss scalability and broader applicability

#### Data Sources [8 marks]
- [ ] Document primary data source (Buffalo Open Data Portal)
- [ ] Cite and link all data sources
- [ ] Describe dataset attributes (34 columns)
- [ ] Note: 1.13M rows exceeds 50k minimum requirement

#### Data Cleaning/Processing [20 marks]
- [ ] Document 10+ distinct cleaning operations
- [ ] Explain WHY each operation was necessary
- [ ] Explain HOW each was implemented
- [ ] Verify pipeline runs in fresh environment (teammate test)
- [ ] Include reproducibility confirmation statement

#### Dead Ends [5 marks]
- [ ] Document 3+ approaches that didn't work
- [ ] Explain what was learned from each failure
- [ ] Examples to document:
  - [ ] Initial geocoding issues (97% invalid coordinates)
  - [ ] Tried approaches for handling missing neighborhoods
  - [ ] Any API/scraping attempts that failed

#### Exploratory Data Analysis [20 marks]
- [ ] Include 10+ significant EDA operations
- [ ] Add figures with proper labels and titles
- [ ] Add tables where appropriate
- [ ] Explain how EDA informed cleaning decisions
- [ ] Follow John Tukey's principles

#### Surprise Findings [5 marks]
- [ ] Describe what surprised you in the data
- [ ] Explain how it changed your approach
- [ ] Use domain-specific reasoning
- [ ] Examples:
  - [ ] 2022 had 28% spike (larger than COVID year 2020)
  - [ ] Weekend response times faster than weekdays
  - [ ] Housing violations dominate (14.8%)

#### Design Decisions Section
- [ ] Document key technical choices made
- [ ] Explain rationale for each decision

---

### Code Deliverables - GitHub (25 marks)

#### Code Organization & Readability [10 marks]
- [ ] Clear file/folder structure
- [ ] Meaningful variable/function names
- [ ] Consistent code style
- [ ] Appropriate comments

#### README Quality [5 marks]
- [ ] Project overview/description
- [ ] Setup instructions (< 10 min to reproduce)
- [ ] How to run each script
- [ ] Dependencies listed
- [ ] NO Colab notebooks

#### Git Practices [5 marks]
- [ ] 20+ total commits
- [ ] 5+ commits per team member
- [ ] Commits across 5+ different days
- [ ] Meaningful commit messages
- [ ] No commits > 500 lines

#### Dependencies & Reproducibility [5 marks]
- [ ] Complete requirements.txt
- [ ] Code runs via `pip install -r requirements.txt`
- [ ] Tested in fresh environment

---

## Phase 2 Checklist (Due March 27, 2026)

### Vaishak — SARIMA + Prophet + MCP
- [x] `src/models/train_sarima.py` — SARIMA(1,1,1)(1,1,1,12), MAE=1037, MAPE=11.8%
- [x] `src/models/train_prophet.py` — Prophet + US holidays, MAE=1003, MAPE=11.6%
- [x] `src/mcp/server.py` — FastMCP server with `predict` + `model_info` tools
- [x] `src/mcp/README.md` — Setup docs, Claude Desktop config, example usage
- [x] `src/mcp/REFLECTION.md` — Model Choice, Deployment Challenges, Forward-Looking
- [x] `models/prophet_model.pkl` — Trained model for MCP server
- [x] `models/sarima_model.pkl` — Trained SARIMA model
- [x] Updated `README.md` with Phase 2 section
- [x] Updated `requirements.txt` with prophet, xgboost, mcp

### Sanika — RF + XGBoost + Report Structure
- [ ] `src/models/train_rf.py`
- [ ] `src/models/train_xgboost.py`
- [ ] Google Doc structure setup
- [ ] Algorithm comparison section (9 marks)

### Hariharaa — K-Means + K-NN + Visualizations
- [ ] `src/models/train_kmeans.py`
- [ ] `src/models/train_knn.py`
- [ ] Visualizations for all 6 algorithms

### Rohan — Statistical Tests + Design Decisions
- [ ] `src/models/statistical_tests.py`
- [ ] Kruskal-Wallis H-test
- [ ] Chi-Square test
- [ ] Design Decisions section in Google Doc
- [ ] References section

### Running Phase 2
```bash
# Time series models (Vaishak)
python src/models/train_sarima.py      # → outputs/sarima_forecast.png
python src/models/train_prophet.py     # → outputs/prophet_forecast.png, models/prophet_model.pkl

# MCP server (requires prophet_model.pkl)
python src/mcp/server.py
```

---

## Task Pick List (For Commits)

### Data Cleaning Tasks
- [ ] Add address standardization (clean street names)
- [ ] Add duplicate detection by Case Reference
- [ ] Handle null values in Neighborhood column (8.4% unknown)
- [ ] Validate zipcode format (5 digits)
- [ ] Add logging to track cleaning steps
- [ ] Create cleaning summary report function
- [ ] Add data validation checks

### EDA Tasks
- [ ] Add seasonal heatmap (month × year)
- [ ] Add response time by request type boxplot
- [ ] Add top 10 growing/declining request types chart
- [ ] Add weekday vs weekend comparison
- [ ] Add council district deep dive
- [ ] Add police district vs request type analysis
- [ ] Add correlation analysis improvements
- [ ] Add statistical test interpretations

### Documentation Tasks
- [ ] Update README with full project description
- [ ] Add data dictionary (explain each column)
- [ ] Document all cleaning operations with rationale
- [ ] Document dead ends section content
- [ ] Document surprise findings
- [ ] Add inline comments to complex functions
- [ ] Create CONTRIBUTING.md for team

### Code Improvements
- [ ] Add error handling to data_collection.py
- [ ] Add progress bars (tqdm) to long operations
- [ ] Create config.py for paths/constants
- [ ] Add input validation to functions
- [ ] Refactor repeated code into utilities
- [ ] Add type hints to all functions
- [ ] Add docstrings to all functions

---

## Project Structure
```
buffalo-311-analysis/
├── data/
│   ├── raw/                    <- Original downloaded data
│   └── processed/              <- Cleaned data files
├── outputs/                    <- Generated charts & CSV tables
├── src/
│   ├── data_collection.py      <- Downloads from Buffalo Open Data
│   ├── data_cleaning.py        <- 11 cleaning operations
│   ├── eda.py                  <- Main EDA orchestrator
│   ├── eda_core.py             <- Shared utilities & config
│   ├── eda_temporal.py         <- Time-based analysis
│   ├── eda_categorical.py      <- Type/status analysis
│   └── eda_geographic.py       <- Location/response time analysis
├── TEAM_GUIDE.md               <- This file
├── COMMIT_PLAN.md              <- Commit schedule
├── README.md                   <- Project overview
└── requirements.txt            <- Python dependencies
```

---

## Running the Pipeline
```bash
# Step 1: Get data (downloads ~350MB)
python src/data_collection.py

# Step 2: Clean data (creates 311_cleaned.csv)
python src/data_cleaning.py

# Step 3: Run EDA (generates all visualizations)
python src/eda.py

# Outputs saved to outputs/ folder
```

---

## Commit Message Format

| Type | When to Use | Example |
|------|-------------|---------|
| `feat:` | New feature | `feat: add neighborhood heatmap` |
| `fix:` | Bug fix | `fix: handle missing dates` |
| `docs:` | Documentation | `docs: update README setup` |
| `style:` | Formatting only | `style: fix chart labels` |
| `refactor:` | Code restructure | `refactor: split eda.py into modules` |
| `test:` | Adding tests | `test: add cleaning validation` |
| `chore:` | Maintenance | `chore: update requirements.txt` |

---

## Quick Reference

**Key Stats for Report:**
```
Total Records:     1,128,236
Date Range:        July 2008 - May 2024
Resolution Rate:   99.4%
Median Response:   4.8 days (114 hours)
Top Type:          Housing Violations (14.8%)
Top Department:    Public Works (63.5%)
Peak Year:         2022 (99,468 requests)
Neighborhoods:     36
```

**Data Source Citation:**
```
City of Buffalo. (2024). 311 Service Requests (July 2008 - May 2024).
Buffalo Open Data Portal.
https://data.buffalony.gov/Quality-of-Life/311-Service-Requests-July-2008-May-2024-/whkc-e5vr
```

---

## Deadlines

| Date | Deliverable |
|------|-------------|
| **Feb 20** | Workshop presentation (slides) |
| **Feb 27 @ 11:59 PM** | Final submission |

## Submission Requirements
1. Submit `.txt` file to UBLearns containing:
   - GitHub repo URL
   - Google Doc report link
2. Google Doc shared with instructors (Commenter access)
3. Invite instructor/grader/TA to GitHub repo

## EDA Outputs Added
- Seasonal heatmap (month × year): `eda_seasonal_heatmap.png`
- Response time by request type (boxplot): `eda_response_time_by_type.png`
- Neighborhood request density map: `eda_neighborhood_map.png`
- Top 10 growing request types: `eda_top_growing_types.png`
- Weekday vs weekend comparison: `eda_weekday_weekend.png`
- Council district analysis: `eda_council_district_analysis.png`
- Police district vs request type: `eda_police_district_by_type.png`
