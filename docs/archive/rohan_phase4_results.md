# Rohan — Phase 4 Visualization and Results Handoff

This file is the report-ready handoff for the final visualization and results sections of Phase 4.
It is written so Vaishak can lift paragraphs directly into the final IEEE/ACM report with minimal
editing.

---

## Recommended Figures To Use

### Figure A — Final dashboard

- File: `report/fig_phase4_dashboard.png`
- Suggested caption:
  "Phase 4 final results dashboard combining neighborhood equity, demand forecasting, weather
  signal strength, and stakeholder-facing outcome metrics."

### Figure B — Holdout forecast

- File: `report/fig_forecast_holdout.png`
- Suggested caption:
  "Six-month holdout comparison between baseline Prophet and weather-aware Prophet. Adding
  weather regressors reduces forecast error and stabilizes the seasonal peaks."

### Figure C — Weather coefficients

- File: `report/fig_weather_coefs.png`
- Suggested caption:
  "Weather-regressor coefficient magnitudes for the enhanced forecasting model. Snowfall and
  extreme heat carry the clearest positive relationship with monthly 311 demand."

### Figure D — Neighborhood map

- File: `outputs/eda_neighborhood_map.png`
- Suggested caption:
  "Geographic view of Buffalo 311 activity and neighborhood-level service burden. The map helps
  ground the equity analysis in place rather than presenting it as abstract summary statistics."

---

## Results And Analysis Draft

The Phase 4 visualization package focuses on presenting the final project as a coherent stakeholder
story rather than as disconnected model outputs. The dashboard combines four kinds of evidence:
forecasting performance, geographic inequity, weather sensitivity, and model-driven operational
recommendations. This is important because the Buffalo 311 project is not just a prediction task.
Its practical value comes from linking city demand patterns, neighborhood disparities, and service
planning decisions in one view.

The forecasting results show that monthly 311 demand is sufficiently structured to support proactive
planning. The weather-aware Prophet model reaches a mean absolute percentage error of roughly
11.6%, slightly outperforming the SARIMA baseline and clearly outperforming a pure seasonal
trend narrative. This means the City can use recent and expected weather conditions to estimate
near-term request surges with useful accuracy, especially in winter and extreme-heat months.

The visualization also highlights that response-time inequity is not anecdotal. The Kruskal-Wallis
test on neighborhood response times remains strongly significant (H = 7240.4, p < 0.001), which
confirms that the gap between neighborhoods is structurally real rather than random variation.
The neighborhood map provides an accessible visual anchor for that conclusion, making it easier to
show non-technical audiences where service burden concentrates.

Rohan's weather integration work strengthens the interpretation of both demand spikes and service
stress. Snowfall and snow-day indicators emerge as the strongest weather-linked drivers of 311
volume, while extreme heat is associated with increased park, sanitation, and related quality-of-life
complaints. In practice, this means Buffalo can anticipate not just higher request counts, but also
shifts in the mix of likely request types as conditions change.

The final dashboard is therefore not a decorative summary. It is the project's capstone artifact:
it gives planners, equity auditors, and operations staff one place to understand what is happening,
why it is happening, and which decisions the analysis supports next.

---

## Stakeholder Impact Draft

For operations teams, the strongest practical takeaway is that seasonal and weather-aware
forecasting can support earlier crew allocation, especially before snowfall-driven infrastructure
complaints surge. For equity-focused stakeholders, the main takeaway is that slower-service
neighborhoods do not merely experience higher demand; they also absorb disproportionate delays
when adverse conditions increase system pressure. For policy and planning audiences, the results
show that Buffalo's 311 system can be studied as both a service-delivery pipeline and an urban
equity signal.

---

## Limitations And Future Work Draft

The main limitation of the weather-driven visualization is spatial resolution. The NOAA series comes
from a single airport station, while Buffalo's lake-effect weather varies meaningfully across the city.
A gridded or multi-station product would improve neighborhood-level interpretation. A second
limitation is that part of the relationship between weather and 311 demand is seasonal co-movement,
so further deseasonalized modeling would tighten the causal story. Future work should extend the
dashboard from a static artifact into a fully interactive city-facing tool, ideally with neighborhood
filters, request-type drill-down, and regularly refreshed forecasts.

---

## Recommended Placement In Final Report

- Put the dashboard figure in **Results & Analysis**
- Put the stakeholder impact paragraph at the end of **Results** or start of **Discussion**
- Put the limitations/future work paragraph in **Discussion**
- Use the neighborhood map and forecast comparison as the two strongest supporting visuals if the
  page limit becomes tight
