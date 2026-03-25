# Project Improvements Plan - Buffalo 311 Response

This document outlines proposed improvements to the project's data cleaning pipeline and Exploratory Data Analysis (EDA) scripts to address accuracy concerns, enhance real-world applicability (use cases), and improve code quality.

## Proposed Changes

### 1. Data Cleaning Enhancements (`src/data_cleaning.py`)

**Goal:** Improve data integrity, handle edge cases, and add robust geographic validation for Buffalo, NY.

#### [MODIFY] [data_cleaning.py](file:///Users/vaishak/Downloads/projects/DIC/project-repo/src/data_cleaning.py)
*   **Enhance Geographic Validation:** Currently, bounds checking might be too loose or missing. Implement strict latitude/longitude bounding box validation specifically for Buffalo city limits.
    *   *Implementation:* Add a function `validate_coordinates(df)` that filters out coordinates falling significantly outside the expected `(42.82, -78.91)` to `(42.96, -78.79)` range, replacing them with NaN or dropping them based on a defined threshold.
*   **Standardize Address Fields:** Address strings can be messy.
    *   *Implementation:* Add regex-based standardization for common street suffixes (e.g., "St.", "Street", "ST" -> "ST") and handle inconsistent capitalization in `Address` and `Neighborhood` columns.
*   **Timezone Consistency Check:** Ensure all datetime parsing explicitly handles timezones if present, or forcibly converts to a consistent local timezone (EST/EDT) to avoid errors in response time calculations.
*   **Advanced Duplicate Detection:** Go beyond exact row duplicates.
    *   *Implementation:* Look for logical duplicates: same address, same request type, created within a very short time window (e.g., 2 hours), keeping only the first instance of a likely repeated submission by a resident.

### 2. EDA Accuracy & Use Case Expansion (`src/eda_temporal.py`, `src/eda_core.py`)

**Goal:** Provide deeper, more actionable insights beyond basic descriptive statistics.

#### [MODIFY] [eda_temporal.py](file:///Users/vaishak/Downloads/projects/DIC/project-repo/src/eda_temporal.py)
*   **Response Time Anomaly Detection:** Instead of just mean/median response times, identify SLAs (Service Level Agreements) if possible, or calculate historical percentiles (e.g., 90th percentile response time) to highlight outliers and process bottlenecks.
    *   *Add function:* `analyze_response_time_outliers(df)` to visualize the tail end of the response time distribution.
*   **Predictive Workload Indicators:** Identify which types of requests have the highest *variance* in volume to help city planning allocate resources more effectively.

#### [MODIFY] [eda_core.py](file:///Users/vaishak/Downloads/projects/DIC/project-repo/src/eda_core.py)
*   **Geospatial Clustering Preparation:** Ensure the cleaned geographic data is exported in a format instantly ready for clustering algorithms (e.g., DBSCAN for finding problem hotspots).
*   **Add "Use Case" Meta-categories:** Group raw 311 request types into broader actionable categories (e.g., "Infrastructure Maintenance", "Public Safety", "Sanitation") for executive-level summaries.
    *   *Implementation:* Create a mapping dictionary and apply it to create a new `Category_HighLevel` column during EDA preprocessing.

### 3. Pipeline Metrics and Logging

#### [MODIFY] [data_cleaning.py](file:///Users/vaishak/Downloads/projects/DIC/project-repo/src/data_cleaning.py)
*   **Detailed Quality Report:** Output a JSON or text report detailing exactly how many rows were dropped at *each* step and why (e.g., invalid date format, missing coordinates, duplicate). This is crucial for verifying pipeline accuracy.

---

## Verification Plan

Since this plan is for documentation purposes and no code will be implemented right now, verification consists of reviewing this plan against project requirements.

### Review Steps
1.  **Readability:** Ensure the proposed changes clearly state the *Why* and *How*.
2.  **Relevance:** Verify these improvements align with actual data science best practices for tabular urban dataset analysis.
3.  **Feasibility:** Confirm the proposed Python/Pandas operations (regex, bounding boxes, percentiles) are standard and achievable within the existing architecture.
