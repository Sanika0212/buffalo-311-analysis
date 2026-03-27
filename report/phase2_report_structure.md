# Phase 2 Report Structure

This local outline mirrors the report setup assigned to Sanika in the task-division plan. The shared Google Doc is still external to the repo, but the repo now also includes a ready-to-paste draft in `report/sanika_phase2_writeup.md` plus the tuned comparison artifacts in `outputs/`.

## Required Order

1. Title and team members
2. Workshop slides link and repository link
3. Algorithm 1: Random Forest
4. Algorithm 2: XGBoost
5. Algorithm 3: SARIMA
6. Algorithm 4: Prophet
7. Algorithm 5: K-Means
8. Algorithm 6: K-NN or statistical-method swap
9. Algorithm Comparison (3+ algorithms)
10. Dead Ends
11. MCP Deployment
12. Design Decisions
13. References

## Ownership Notes

- Sanika: report setup, Random Forest, XGBoost, algorithm comparison, final formatting pass
- Vaishak: SARIMA, Prophet, MCP deployment, repo-facing docs
- Hariharaa: K-Means, K-NN, visualizations, one dead end
- Rohan: statistical methods, design decisions, references

## Appendix C Template

Repeat this template once per algorithm. Keep each algorithm write-up to one page excluding figures.

### 1. Why This Algorithm?

- Which Phase 1 use case(s) does it address?
- Why is the algorithm appropriate for the problem?
- What did the team expect it to reveal?

### 2. How We Used It

- Preprocessing and feature preparation
- Key hyperparameters and why they were chosen
- Tuning approach
- Runtime constraints or engineering tradeoffs

### 3. What Happened

- One clear visualization
- One small table of performance metrics
- One short interpretation paragraph

### 4. What We Learned

- Did it work well or poorly?
- What did the result teach us about the data?
- If it was a dead end, why did it fail and what did we learn?

## Sanika Sections

### Random Forest

- Script: `src/models/train_rf.py`
- Deliverables: metrics CSV, tuning-results CSV, confusion matrix, feature-importance chart, model artifact
- Citation: Breiman (2001)
- Current result: accuracy `0.580`, macro F1 `0.570`

### XGBoost

- Script: `src/models/train_xgboost.py`
- Deliverables: metrics CSV, tuning-results CSV, confusion matrix, feature-importance chart, model artifact
- Citation: Chen and Guestrin (2016)
- Current result: accuracy `0.609`, macro F1 `0.588`

### Algorithm Comparison

- Compare at least three classification models head-to-head
- Minimum discussion points: accuracy, precision, recall, F1, training time, interpretability
- Repo artifact: `outputs/classification_model_comparison.csv`
- Visual artifact: `outputs/classification_model_comparison.png`
- Completed models: `Random Forest`, `XGBoost`, `KNN Baseline`
- Best current model: `XGBoost`
- Narrative draft: `report/sanika_phase2_writeup.md`

## Dead Ends

- Sanika candidate dead end: attempting to model raw continuous response time directly before discretizing into balanced service-speed buckets
- Hariharaa candidate dead end: sparse-coordinate clustering failure from mostly invalid geocodes

## Final Submission Reminder

- Submit the required `.txt` file with the GitHub URL and Google Doc link
- Keep commit messages meaningful
- Paste the repo-ready draft from `report/sanika_phase2_writeup.md` into the shared Google Doc, then do one final formatting pass before submission
