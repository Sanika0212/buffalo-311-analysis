# Team Quick Start Guide - Buffalo 311 Project

## Getting Started (One Time Setup)
```bash
# Clone the repo
git clone https://github.com/Gustav-Proxi/buffalo-311-analysis.git
cd buffalo-311-analysis

# Install dependencies
pip install -r requirements.txt

# Download data (if not already present)
python src/data_collection.py
```

---

## Daily Workflow
```bash
# 1. Always pull first
git pull

# 2. Do your task (edit files)

# 3. Check what you changed
git status

# 4. Add your files
git add src/your_file.py

# 5. Commit with good message
git commit -m "feat: description of what you did"

# 6. Push
git push
```

---

## Pick Your Tasks (Check Off When Done)

### Data Cleaning Tasks
- [ ] Add address standardization (clean street names)
- [ ] Add duplicate detection by Case Reference
- [ ] Handle null values in Neighborhood column
- [ ] Validate zipcode format (5 digits)
- [ ] Add logging to track cleaning steps
- [ ] Create cleaning summary report function

### EDA Tasks
- [ ] Add seasonal heatmap (month × year)
- [ ] Add response time by request type boxplot
- [ ] Add neighborhood map visualization
- [ ] Add top 10 growing request types chart
- [ ] Add weekday vs weekend comparison
- [ ] Add council district analysis
- [ ] Add police district vs request type analysis

### Documentation Tasks
- [ ] Update README with project description
- [ ] Add data dictionary (explain each column)
- [ ] Document cleaning decisions
- [ ] Add example usage in README
- [ ] Document dead ends we tried
- [ ] Add comments to complex functions

### Code Improvements
- [ ] Add error handling to data_collection.py
- [ ] Add progress bars to long operations
- [ ] Create config file for paths
- [ ] Add unit tests for cleaning functions
- [ ] Refactor repeated code into functions
- [ ] Add type hints to functions

---

## Commit Message Cheat Sheet

| Type | When to Use | Example |
|------|-------------|---------|
| `feat:` | New feature | `feat: add neighborhood heatmap` |
| `fix:` | Bug fix | `fix: handle missing dates` |
| `docs:` | Documentation | `docs: update README setup steps` |
| `style:` | Formatting | `style: fix chart labels` |
| `refactor:` | Code cleanup | `refactor: simplify cleaning pipeline` |
| `test:` | Tests | `test: add validation tests` |

---

## Project Structure
```
buffalo-311-analysis/
├── data/
│   ├── raw/              <- Original data (don't edit)
│   └── processed/        <- Cleaned data
├── outputs/              <- Generated charts & tables
├── src/
│   ├── data_collection.py  <- Downloads data
│   ├── data_cleaning.py    <- Cleans data
│   └── eda.py              <- Creates visualizations
├── README.md
└── requirements.txt
```

---

## Running the Pipeline
```bash
# Step 1: Get data
python src/data_collection.py

# Step 2: Clean data
python src/data_cleaning.py

# Step 3: Run EDA
python src/eda.py

# All outputs go to outputs/ folder
```

---

## Quick Tips

**Before you start working:**
```bash
git pull   # Always!
```

**Keep commits small:**
- One feature = one commit
- ~50-200 lines max
- Don't bundle multiple changes

**Stuck? Check the data:**
```python
import pandas as pd
df = pd.read_csv('data/processed/311_cleaned.csv')
df.head()
df.columns
df['Type'].value_counts()
```

**Avoid merge conflicts:**
- Tell team what file you're editing
- Pull often
- Push when done (don't sit on changes)

---

## Key Deadlines
| Date | What |
|------|------|
| Feb 20 | Workshop (slides) |
| Feb 27 | Final submission |

## Requirements Checklist
- [ ] 20+ total commits
- [ ] 5+ commits per person
- [ ] Commits on 5+ different days
- [ ] Meaningful commit messages
- [ ] <500 lines per commit
