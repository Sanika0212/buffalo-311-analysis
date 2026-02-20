# Commit Plan - Buffalo 311 Project

## Requirements
- **20+ commits total** (5 per member minimum)
- **5+ different days** with commits
- **<500 lines** per commit (avoid flags)
- **Meaningful commit messages**

## Current Status (Feb 19)
- Commits: 3
- Days: 1
- Remaining: 17+ commits over 4+ more days

---

## Team Member Assignments

### Member 1 (Vaishak) - Data & Infrastructure
| Day | Task | Commit Message |
|-----|------|----------------|
| Feb 20 | Fix geolocation bounding box in data_cleaning.py | `fix: correct Buffalo lat/lon bounds for geolocation validation` |
| Feb 21 | Add data validation checks | `feat: add data integrity validation functions` |
| Feb 22 | Update README with setup instructions | `docs: add detailed setup and run instructions to README` |
| Feb 23 | Add requirements.txt updates | `chore: update dependencies in requirements.txt` |
| Feb 24 | Add data source documentation | `docs: document data sources and API endpoints` |

### Member 2 - EDA Visualizations
| Day | Task | Commit Message |
|-----|------|----------------|
| Feb 20 | Add seasonal analysis visualization | `feat: add seasonal pattern analysis to EDA` |
| Feb 21 | Add heatmap for type × neighborhood | `feat: add type-neighborhood heatmap visualization` |
| Feb 22 | Add time series decomposition | `feat: add time series trend decomposition` |
| Feb 23 | Improve chart styling/labels | `style: improve EDA chart formatting and labels` |
| Feb 24 | Add response time percentile analysis | `feat: add response time percentile breakdown` |

### Member 3 - Data Cleaning & Processing
| Day | Task | Commit Message |
|-----|------|----------------|
| Feb 20 | Add address standardization | `feat: standardize street address formatting` |
| Feb 21 | Add duplicate detection by case ID | `feat: add case reference duplicate detection` |
| Feb 22 | Handle edge cases in date parsing | `fix: handle edge cases in datetime parsing` |
| Feb 23 | Add data quality report generation | `feat: generate data quality summary report` |
| Feb 24 | Optimize cleaning pipeline performance | `perf: optimize data cleaning for large datasets` |

### Member 4 - Analysis & Documentation
| Day | Task | Commit Message |
|-----|------|----------------|
| Feb 20 | Add neighborhood comparison analysis | `feat: add neighborhood comparison metrics` |
| Feb 21 | Add year-over-year growth analysis | `feat: calculate YoY growth rates by category` |
| Feb 22 | Document dead ends in code comments | `docs: document attempted approaches and dead ends` |
| Feb 23 | Add statistical test documentation | `docs: add interpretation of statistical tests` |
| Feb 24 | Final code cleanup and comments | `refactor: clean up code and add docstrings` |

---

## Commit Message Format
Use conventional commits:
- `feat:` - New feature
- `fix:` - Bug fix
- `docs:` - Documentation
- `style:` - Formatting (no code change)
- `refactor:` - Code restructuring
- `perf:` - Performance improvement
- `test:` - Adding tests
- `chore:` - Maintenance tasks

## Example Workflow for Each Member
```bash
# 1. Pull latest changes
git pull origin main

# 2. Make your changes (edit files)

# 3. Stage only your changes
git add src/specific_file.py

# 4. Commit with meaningful message
git commit -m "feat: add neighborhood comparison metrics"

# 5. Push to remote
git push origin main
```

## Daily Check-in Schedule
| Day | Min Commits | Cumulative |
|-----|-------------|------------|
| Feb 19 | 3 | 3 ✓ |
| Feb 20 | 4 | 7 |
| Feb 21 | 4 | 11 |
| Feb 22 | 4 | 15 |
| Feb 23 | 4 | 19 |
| Feb 24 | 3 | 22 |
| Feb 25-27 | Buffer | 22+ |

## Important Notes
1. **Each person commits their own work** - Don't have one person commit for everyone
2. **Pull before you push** - Avoid merge conflicts
3. **Small, focused changes** - One task per commit
4. **Test before committing** - Make sure code runs
