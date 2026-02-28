# Buffalo 311: Urban Service Delivery Efficiency & Equity Analysis

## Overview
Analysis of Buffalo's 311 service request data (2008–present) to uncover patterns in response times, service equity across neighborhoods, and seasonal demand trends. This project uses two datasets from the Buffalo Open Data Portal covering 1.2M+ non-emergency service requests.

Course: EAS 587 — Spring 2026
Phase: 1 — Data Acquisition, Cleaning & EDA

---

## Research Questions & Answers

### 1. How have 311 request volumes and types shifted over 16 years — and what drives those changes?
*   **Volume Trend:** Request volumes grew steadily from roughly ~60,000 per year entirely in 2009–2013, up to a massive peak of nearly **100,000 requests in 2022** (99,548), before settling to ~83,000 in 2023. 
*   **Request Types:** The most common issues are remarkably persistent over time. **"Housing Violations"** and **"Totes Replace"** have been the top two complaints consistently across the 2010s and 2020s. However, the 3rd most common issue has shifted: in 2010 it was *Streetlights*, in 2015 it was *Street Snow Plowing*, and in 2020–2024 it has become *Garbage Missed Pick Up*. This suggests an ongoing, long-term challenge with housing stock, while sanitation and infrastructure (garbage/snow/lights) compete for the rest of the city's attention depending on the year's climate or operational efficiency.

### 2. Which neighborhoods experience the slowest response times, and do patterns correlate with demographics?
*   **Slowest Neighborhoods:** The neighborhoods with the slowest median response times (time to close) are:
    1.  **Schiller Park** (144.7 hours / ~6 days)
    2.  **Kensington-Bailey** (142.0 hours)
    3.  **Kenfield** (141.8 hours)
    4.  **Riverside** (141.7 hours)
*   **Fastest Neighborhoods:** By stark contrast, **Central** (58.6 hours) is serviced almost 3 times faster than the slowest neighborhoods. Areas like **Allentown** (94.7 hours) and **Lower West Side** (94.6 hours) are also handled relatively quickly.
*   **Equity/Demographic Correlation:** While the 311 dataset itself lacks demographic columns, these spatial patterns show a clear divide. Commercial hubs and more affluent/gentrified areas (Central, Allentown) receive vastly faster service compared to residential areas on the East Side (Kensington-Bailey, Schiller Park), strongly pointing toward potential service equity disparities that warrant further demographic analysis.

### 3. Can we identify seasonal or recurring issues to help the city allocate resources proactively?
Absolutely. There is a deeply predictable seasonal rotation of issues:
*   **Winter (e.g., January):** *Street Snow Plowing* becomes a massive issue, predictably ranking right behind *Totes Replace*.
*   **Spring (e.g., April):** As the snow clears, *Pot Hole* complaints spike dramatically into the top three issues as the freeze-thaw cycle destroys roads.
*   **Summer (e.g., July):** *Housing Violations* hit their absolute peak (nearly 20k requests in July historically), likely due to overgrown grass, exterior property maintenance, and visible structural/sanitation issues, alongside a spike in *Garbage Missed Pick Up*.
*   **Fall (e.g., October):** *Streetlights* complaints start rising as the days get shorter.

**Recommendation for the City:** Resources should be cyclically rotated—heavily staffing pothole crews in April/May, shifting focus to housing code inspectors in the summer, and prepping snow and tote-replacement logistics for the winter.
