# Phase 1 Report Deliverable - Buffalo 311 Analysis

**Course:** EAS 587 Spring 2026
**Team:** [Insert Team Name / Members]
**Project Title:** Buffalo 311: Urban Service Delivery Efficiency & Equity Analysis

---

## 1. Workshop Slides
*(Attach or link to the 1-3 slide deck here)*
[Link to Slides]

---

## 2. Problem Statement

### Problem Context & Significance
The City of Buffalo, like many older industrial cities, faces significant challenges in maintaining infrastructure and providing equitable municipal services. The 311 service request system provides a direct line between residents and the city government. By analyzing over 16 years of data, we can uncover patterns in service delivery that might otherwise go unnoticed.

**Real-world examples of impact:**
1.  **Infrastructure Decay:** Unaddressed potholes or broken streetlights lead to vehicle damage and safety hazards for residents.
2.  **Housing Quality:** Persistent housing violations degrade neighborhood quality of life and create public health risks for vulnerable tenants.
3.  **Resource Bottlenecks:** Predictable seasonal surges (e.g., snow plowing or tote replacement) strain city resources, resulting in backlog and resident frustration.

**Significance:**
With over 1.2 million non-emergency requests processed since 2008, the 311 system represents a massive operational cost for the city. Addressing inefficiencies or identifying disparities in response times (e.g., the ~86-hour gap in median response time between the fastest and slowest served neighborhoods) can directly improve the lives of thousands of residents and optimize the city’s budget distribution.

### Project Impact & Use Cases
Our analysis provides actionable intelligence for city officials and community advocates.

**Use Cases & Target Users:**
1.  **City Planners / DPW Management:** Predictive resource allocation based on seasonal trends (e.g., scaling up pothole repair teams precisely in April/May). *Benefit:* Reduced backlogs and cost savings from optimized staffing.
2.  **Common Council Members:** Identifying service equity gaps in specific districts (e.g., East Side neighborhoods experiencing slower response times). *Benefit:* Data-backed evidence to argue for targeted neighborhood investment.
3.  **Housing Inspectors:** Identifying geographic hotspots for chronic housing violations. *Benefit:* Proactive enforcement sweeps in high-risk areas before complaints are filed.
4.  **Community Advocates / Neighborhood Associations:** Transparency into city responsiveness. *Benefit:* Empowering citizens to hold local government accountable for equitable service delivery.

**Differentiation & Scalability:**
Unlike raw city dashboards that only show current open tickets, our approach provides longitudinal trend analysis and geographic disparity modeling. This framework is highly scalable and can be applied to any municipality that uses the standardized Open311 data format.

---

## 3. Data Sources
1.  **Buffalo 311 Service Requests (2008 - Present):** Acquired from the Open Data Buffalo portal. Contains over 1.2 million rows detailing request types, locations, and timestamps.
    *   *Link:* [Open Data Buffalo 311 Dataset]
2.  *(Add any secondary data sources such as Census demographic data or weather data here if used)*

---

## 4. Data Cleaning/Processing
*(Document at least 10 distinct operations as per requirements)*

1.  **Removed Exact Duplicates:** Dropped identical rows resulting from dataset overlaps spanning different extraction periods.
2.  **Standardized Datetimes:** Converted `OPEN_DATE` and `CLOSED_DATE` to proper Pandas datetime objects to enable temporal arithmetic.
3.  **Filtered Invalid Dates:** Removed records where the `CLOSED_DATE` was before the `OPEN_DATE` (logical impossibility).
4.  **Calculated Response Time:** Engineered a new feature, `response_time_hours`, to measure the exact duration tickets remained open.
5.  **Geographic Bounding Box:** Filtered out wild GPS coordinates by strictly restricting latitude and longitude to Buffalo city limits.
6.  **Handled Missing Coordinates:** Imputed or dropped rows lacking latitude/longitude depending on the downstream geographic analysis needs.
7.  **Standardized Address Formatting:** Used regex to unify street suffixes (e.g., converting "Street", "St.", "ST" into a singular format) for consistent grouping.
8.  **Cleaned Categorical Data:** Standardized casing in `Neighborhood` and `Type` columns to prevent fragmentation of categories.
9.  **Extracted Temporal Features:** Created `year`, `month`, and `day_of_week` columns from `OPEN_DATE` for seasonality analysis.
10. **High-Level Categorization:** Mapped highly granular request sub-types into broader actionable categories (e.g., "Sanitation", "Infrastructure", "Property Maintenance").

*Verification:* The pipeline (`src/data_cleaning.py`) runs successfully in a fresh environment via `requirements.txt`.

---

## 5. Exploratory Data Analysis (EDA)
*(Document at least 10 significant EDA operations, referencing generated charts)*

1.  **Yearly Volume Trend:** Analyzed total requests per year, finding a peak in 2022 approaching 100,000 requests.
2.  **Top Request Types:** Identified "Housing Violations" and "Totes Replace" as the absolute highest volume complaints historically.
3.  **Type Evolution Over Decades:** Tracked the 3rd most common issue shifting from *Streetlights* (2010), to *Snow Plowing* (2015), to *Garbage Missed Pick Up* (2020+).
4.  **Response Time Distribution:** Visualized the extreme right-skew of response times, necessitating the use of medians rather than means for accurate representation.
5.  **Geographic Response Disparity:** Mapped median response times by neighborhood, revealing a massive gap (e.g., Central at 58 hours vs. Schiller Park at 144 hours).
6.  **Monthly Seasonality:** Created volume charts by month, showing clear cyclical patterns driven by weather.
7.  **Seasonal Issue Spikes:** Identified exact correlations between seasons and request types (e.g., Pot Holes in Spring, Housing Violations in Summer).
8.  **Weekday vs. Weekend Volume:** Compared reporting rates, noting expected drops during weekends when municipal offices are generally closed.
9.  *(Add additional EDA point from your generated charts)*
10. *(Add additional EDA point from your generated charts)*

---

## 6. Dead Ends
1.  **Mean Response Time Tracking:** Initially attempted to evaluate service efficiency using average (mean) response times. *Lesson Learned:* A handful of tickets left open for years severely skewed the metric, teaching us that median or percentile analysis is practically mandatory for 311 data.
2.  **Granular Address Matching:** Attempted to analyze repeat complaints for exact specific addresses. *Lesson Learned:* Due to typos and inconsistent abbreviations in the raw text, simple group-by operations failed. Realized regex standardization is required first.
3.  **Relying purely on Zip Codes:** Attempted spatial analysis using only provided Zip Codes. *Lesson Learned:* Zip codes in Buffalo overlap drastically with diverse neighborhoods; switching to City Council Districts or Neighborhoods provided much clearer socio-economic boundaries.

---

## 7. Surprise Findings
The absolute dominance of **Housing Violations** year over year was surprising. In many cities, standard infrastructure issues (potholes, garbage) dominate the top spots. The fact that housing violations peak at nearly 20,000 requests in July alone suggests a systemic, structural issue with Buffalo's aging housing stock and absentee landlordism, rather than just routine municipal complaints like missed garbage.

Furthermore, the scale of internal disparity was shocking: the fact that data shows some neighborhoods have a median wait time of nearly *a week*, while others are serviced in under 3 days, points toward a critical need for equity auditing in how work orders are dispatched.

---

## 8. Design Decisions
*   **Modular Architecture:** We separated the code into `data_cleaning.py` and distinct EDA modules (`eda_temporal.py`, `eda_geographic.py`) to keep the codebase maintainable and readable.
*   **Median over Mean:** Chosen for all response time aggregations to robustly handle the extreme outliers inherent in government bureaucratic data.
*   **Geographic Filtering:** Chose to drop/filter records with coordinates outside of Buffalo rather than attempt complex imputation, ensuring spatial analysis remains strictly accurate to the city limits.

---

## 9. References
[1] Open Data Buffalo, "311 Service Requests", Buffalo, NY.
[2] John W. Tukey, Exploratory Data Analysis, Addison-Wesley, 1977.
