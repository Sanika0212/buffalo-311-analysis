# Rohan — Phase 4 Presentation Talk Track

This is the handoff note Sanika can use when assigning Rohan's speaking section in the final
presentation.

---

## Recommended Timing

- Target length: **3 minutes**
- Best placement: after Hari's model overview and before final wrap-up

---

## Screen / Asset Order

1. `slides/phase4_rohan_dashboard.html`
2. `report/fig_phase4_dashboard.png` as static backup
3. `report/fig_forecast_holdout.png` as backup crop if the browser demo fails

---

## Suggested Script

> "For the final visualization, we wanted one view that ties together demand forecasting, service
> equity, and operational action. This dashboard is the summary of that story."

> "At the top, the KPI cards show the strongest results across the project. Our best forecasting
> setup is Prophet with weather-aware features at about 11.6 percent MAPE. Our best classifier is
> XGBoost, which gives us the strongest request-category prediction performance. And the response
> time statistics show that delays are not small edge cases: the median is about 117 hours, while the
> 90th percentile climbs past 643 hours."

> "The left-side map anchors the equity story geographically. It helps show that service burden is not
> evenly distributed across Buffalo neighborhoods. That is also backed by the neighborhood-level
> statistical test, which is strongly significant."

> "On the right, the holdout forecast and weather coefficient plots explain why the forecasting side is
> useful operationally. Snowfall and extreme heat are not just descriptive variables; they improve our
> ability to anticipate when 311 demand will rise and when city services will face more pressure."

> "The key takeaway is that this project does not stop at prediction. It gives the city a way to forecast
> demand, identify neighborhoods under disproportionate strain, and make better staffing or response
> decisions before backlogs widen."

---

## If Time Is Tight

Use this 45-second compressed version:

> "This final dashboard brings together the project's main outcomes: demand is forecastable, weather
> improves that forecast, neighborhood service inequity is statistically real, and the combined result is
> operationally useful. In short, Buffalo can use this pipeline to anticipate demand spikes and spot
> where slower service is most likely to create equity concerns."

---

## Questions Rohan Should Be Ready For

### Why is weather in the final visualization?

- Because it materially improves forecasting accuracy and explains when service pressure spikes.

### Why include the neighborhood map if the tests are already significant?

- Because significance alone is abstract. The map makes the equity gap interpretable for a non-technical audience.

### What is the practical city decision this supports?

- Pre-positioning crews, planning seasonal staffing, and monitoring neighborhoods likely to face the worst delays during surge conditions.

---

## Backup Notes For Sanika

- If Rohan cannot present, Sanika can read this section directly.
- If the HTML dashboard fails, switch to `report/fig_phase4_dashboard.png`.
- If the static dashboard is too dense for the live screen, use only:
  - `outputs/eda_neighborhood_map.png`
  - `report/fig_forecast_holdout.png`
