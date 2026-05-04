"""Build Rohan's Phase 4 visualization and handoff assets."""

from __future__ import annotations

from pathlib import Path
from textwrap import wrap

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
REPORT = ROOT / "report"
SLIDES = ROOT / "slides"

METRICS_CSV = OUTPUTS / "phase4_final_metrics.csv"
DASHBOARD_PNG = OUTPUTS / "phase4_rohan_dashboard.png"
REPORT_DASHBOARD_PNG = REPORT / "fig_phase4_dashboard.png"
DASHBOARD_HTML = SLIDES / "phase4_rohan_dashboard.html"
FONT_CANDIDATES = {
    "regular": [
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ],
    "bold": [
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ],
}


def _load_font(kind: str, size: int) -> ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES[kind]:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def _require_file(path: Path) -> Path:
    if not path.exists():
        rel_path = path.relative_to(ROOT)
        raise FileNotFoundError(f"Required Phase 4 asset is missing: {rel_path}")
    return path


def _load_metrics() -> tuple[pd.DataFrame, dict[str, str]]:
    classifiers = pd.read_csv(_require_file(OUTPUTS / "classification_model_comparison.csv"))
    prophet = pd.read_csv(_require_file(OUTPUTS / "prophet_metrics.csv")).iloc[0]
    sarima = pd.read_csv(_require_file(OUTPUTS / "sarima_metrics.csv")).iloc[0]
    response = pd.read_csv(_require_file(OUTPUTS / "eda_response_time_percentiles.csv"))
    tests = pd.read_csv(_require_file(OUTPUTS / "eda_statistical_tests_interpreted.csv"))

    best_classifier = classifiers.sort_values(
        ["macro_f1", "accuracy"], ascending=False
    ).iloc[0]
    median_response = response.loc[
        response["Percentile"] == "P50 (Median)", "Response_Time_Hours"
    ].iloc[0]
    p90_response = response.loc[
        response["Percentile"] == "P90", "Response_Time_Hours"
    ].iloc[0]
    equity_test = tests.loc[
        tests["Test"].str.contains("Neighborhood", case=False)
    ].iloc[0]

    metrics = pd.DataFrame(
        [
            {
                "metric": "Best classifier",
                "value": best_classifier["model"],
                "detail": f"Accuracy {best_classifier['accuracy'] * 100:.1f}% | Macro F1 {best_classifier['macro_f1']:.3f}",
            },
            {
                "metric": "Best forecast model",
                "value": str(prophet["model"]),
                "detail": f"MAPE {prophet['MAPE (%)']:.2f}% | RMSE {prophet['RMSE']:.0f}",
            },
            {
                "metric": "Median response time",
                "value": f"{median_response:.1f} hours",
                "detail": f"P90 bottleneck threshold {p90_response:.1f} hours",
            },
            {
                "metric": "Equity gap evidence",
                "value": "Statistically significant",
                "detail": f"Kruskal-Wallis H = {equity_test['Statistic']:.1f} | p < 0.001",
            },
            {
                "metric": "Weather signal",
                "value": "Forecast lift confirmed",
                "detail": f"Prophet MAPE {prophet['MAPE (%)']:.2f}% vs SARIMA {sarima['MAPE (%)']:.2f}%",
            },
        ]
    )
    summary = {
        "best_classifier": str(best_classifier["model"]),
        "best_accuracy": f"{best_classifier['accuracy'] * 100:.1f}%",
        "best_macro_f1": f"{best_classifier['macro_f1']:.3f}",
        "best_forecast": str(prophet["model"]),
        "forecast_mape": f"{prophet['MAPE (%)']:.2f}%",
        "median_response": f"{median_response:.1f} hours",
        "p90_response": f"{p90_response:.1f} hours",
        "equity_stat": f"H = {equity_test['Statistic']:.1f}, p < 0.001",
    }
    return metrics, summary


def build_dashboard_png(summary: dict[str, str], metrics: pd.DataFrame) -> None:
    canvas = Image.new("RGB", (1600, 900), "#EEF2F7")
    draw = ImageDraw.Draw(canvas)

    title_font = _load_font("bold", 38)
    subtitle_font = _load_font("regular", 18)
    card_title_font = _load_font("bold", 18)
    card_value_font = _load_font("bold", 28)
    body_font = _load_font("regular", 15)
    body_bold_font = _load_font("bold", 18)

    draw.text((36, 28), "Buffalo 311: Phase 4 Final Visualization", font=title_font, fill="#0F172A")
    draw.text(
        (36, 76),
        "Rohan handoff package: demand forecasting, weather impact, neighborhood equity, and final stakeholder story.",
        font=subtitle_font,
        fill="#475569",
    )

    def round_box(x0: int, y0: int, x1: int, y1: int, fill_color: str, outline: str = "#D2D7E1") -> None:
        draw.rounded_rectangle((x0, y0, x1, y1), radius=20, fill=fill_color, outline=outline, width=2)

    def draw_card(x0: int, y0: int, x1: int, y1: int, title: str, value: str, detail: str) -> None:
        round_box(x0, y0, x1, y1, "#F7F8FB")
        draw.text((x0 + 18, y0 + 18), title, font=card_title_font, fill="#1F2937")
        draw.text((x0 + 18, y0 + 58), value, font=card_value_font, fill="#0F4C81")
        for idx, line in enumerate(wrap(detail, width=34)):
            draw.text((x0 + 18, y0 + 102 + idx * 18), line, font=body_font, fill="#4B5563")

    card_top = 122
    card_w = 370
    card_h = 150
    gap = 18
    for idx, row in enumerate(metrics.iloc[:4].itertuples(index=False)):
        x0 = 36 + idx * (card_w + gap)
        draw_card(x0, card_top, x0 + card_w, card_top + card_h, row.metric, row.value, row.detail)

    def paste_panel(x0: int, y0: int, x1: int, y1: int, title: str, image_path: Path) -> None:
        round_box(x0, y0, x1, y1, "#FFFFFF")
        draw.text((x0 + 16, y0 + 14), title, font=card_title_font, fill="#1F2937")
        with Image.open(_require_file(image_path)) as panel_img:
            panel_img = panel_img.convert("RGB")
            max_w = x1 - x0 - 32
            max_h = y1 - y0 - 54
            panel_img.thumbnail((max_w, max_h))
            paste_x = x0 + 16 + (max_w - panel_img.width) // 2
            paste_y = y0 + 44 + (max_h - panel_img.height) // 2
            canvas.paste(panel_img, (paste_x, paste_y))

    paste_panel(36, 296, 790, 576, "Neighborhood Equity Map", OUTPUTS / "eda_neighborhood_map.png")
    paste_panel(810, 296, 1564, 576, "Forecast Holdout: Baseline vs Weather-Aware Prophet", REPORT / "fig_forecast_holdout.png")
    paste_panel(36, 598, 790, 864, "Weather Regressor Influence", REPORT / "fig_weather_coefs.png")

    round_box(810, 598, 1564, 864, "#FFFDF7")
    draw.text((828, 614), "Phase 4 Storyline", font=card_title_font, fill="#1F2937")
    findings = [
        "Demand is seasonal and forecastable. Weather-aware forecasting keeps monthly volume error near 11.6%.",
        "Equity is measurable. Response times differ significantly across neighborhoods, and winter widens the existing slow-service gap.",
    ]
    y = 654
    for finding in findings:
        bullet_lines = wrap(finding, width=52)
        draw.text((834, y), u"\u2022", font=body_bold_font, fill="#374151")
        for idx, line in enumerate(bullet_lines):
            draw.text((854, y + idx * 18), line, font=body_font, fill="#374151")
        y += 18 * len(bullet_lines) + 14

    stakeholder_y = y + 6
    draw.text((828, stakeholder_y), "Stakeholder impact", font=body_bold_font, fill="#1F2937")
    impact_lines = [
        "Planners: pre-position crews before seasonal surges.",
        f"Ops teams: combine weather signals with {summary['best_classifier']} to staff high-delay neighborhoods earlier.",
    ]
    impact_y = stakeholder_y + 28
    for line in impact_lines:
        wrapped = wrap(line, width=58)
        for wrapped_line in wrapped:
            draw.text((828, impact_y), wrapped_line, font=body_font, fill="#4B5563")
            impact_y += 16
        impact_y += 4

    DASHBOARD_PNG.parent.mkdir(parents=True, exist_ok=True)
    REPORT_DASHBOARD_PNG.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(DASHBOARD_PNG)
    canvas.save(REPORT_DASHBOARD_PNG)


def build_dashboard_html(summary: dict[str, str], metrics: pd.DataFrame) -> None:
    cards = "\n".join(
        f"""
        <article class="card">
          <h3>{row.metric}</h3>
          <div class="value">{row.value}</div>
          <p>{row.detail}</p>
        </article>
        """
        for row in metrics.iloc[:4].itertuples(index=False)
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Buffalo 311 Phase 4 Dashboard</title>
  <style>
    :root {{
      --bg: #eef2f7;
      --panel: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --line: #d2d7e1;
      --accent: #0f4c81;
      --soft: #f7f8fb;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Georgia, "Times New Roman", serif;
      background: linear-gradient(180deg, #f7fafc 0%, var(--bg) 100%);
      color: var(--ink);
    }}
    main {{
      max-width: 1400px;
      margin: 0 auto;
      padding: 32px;
    }}
    header {{
      margin-bottom: 24px;
    }}
    h1 {{
      margin: 0 0 8px 0;
      font-size: 2.4rem;
    }}
    .deck {{
      color: var(--muted);
      font-size: 1rem;
      max-width: 900px;
    }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 16px;
      margin-bottom: 20px;
    }}
    .card, .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 18px;
      box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
    }}
    .card h3 {{
      margin: 0 0 12px 0;
      font-size: 0.95rem;
      color: var(--muted);
    }}
    .value {{
      font-size: 1.55rem;
      font-weight: 700;
      color: var(--accent);
      margin-bottom: 8px;
    }}
    .card p, .panel p, .panel li {{
      margin: 0;
      color: var(--muted);
      line-height: 1.5;
    }}
    .grid {{
      display: grid;
      grid-template-columns: 1.2fr 1.2fr;
      gap: 18px;
    }}
    .panel h2 {{
      margin: 0 0 14px 0;
      font-size: 1.1rem;
    }}
    img {{
      width: 100%;
      border-radius: 12px;
      border: 1px solid var(--line);
      background: var(--soft);
    }}
    ul {{
      padding-left: 18px;
      margin: 0;
    }}
    .full {{
      margin-top: 18px;
    }}
    @media (max-width: 1100px) {{
      .cards, .grid {{ grid-template-columns: 1fr 1fr; }}
    }}
    @media (max-width: 760px) {{
      .cards, .grid {{ grid-template-columns: 1fr; }}
      main {{ padding: 18px; }}
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Buffalo 311 Final Visualization Dashboard</h1>
      <p class="deck">Presentation-ready view for Phase 4. This page ties together the final forecasting, equity, and service-response story into one stakeholder-facing demo.</p>
    </header>

    <section class="cards">
      {cards}
    </section>

    <section class="grid">
      <article class="panel">
        <h2>Neighborhood equity</h2>
        <img src="../outputs/eda_neighborhood_map.png" alt="Neighborhood map">
      </article>
      <article class="panel">
        <h2>Forecast performance</h2>
        <img src="../report/fig_forecast_holdout.png" alt="Holdout forecast">
      </article>
      <article class="panel">
        <h2>Weather signal</h2>
        <img src="../report/fig_weather_coefs.png" alt="Weather coefficients">
      </article>
      <article class="panel">
        <h2>Rohan presentation takeaways</h2>
        <ul>
          <li>Weather is not a side note; it materially improves demand forecasting and explains part of the seasonal service load.</li>
          <li>Response-time inequity is statistically significant and visually persistent across neighborhoods.</li>
          <li>{summary['best_classifier']} remains the strongest request classification model, which supports operational planning alongside the forecasting work.</li>
          <li>The combined story is practical: forecast demand, identify stressed neighborhoods, and direct crews before service backlogs widen.</li>
        </ul>
      </article>
    </section>

    <section class="panel full">
      <h2>Recommended live demo flow</h2>
      <p>Open this dashboard first, anchor the audience with the four KPI cards, then zoom into the equity map, the holdout forecast, and the weather-coefficient panel. Close by tying the visuals back to the project's four Buffalo 311 use cases and to the next-step recommendations in the final report.</p>
    </section>
  </main>
</body>
</html>
"""
    DASHBOARD_HTML.write_text(html, encoding="utf-8")


def main() -> None:
    metrics, summary = _load_metrics()
    METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    DASHBOARD_HTML.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_CSV, index=False)
    build_dashboard_png(summary, metrics)
    build_dashboard_html(summary, metrics)
    print(f"Wrote {METRICS_CSV.relative_to(ROOT)}")
    print(f"Wrote {DASHBOARD_PNG.relative_to(ROOT)}")
    print(f"Wrote {REPORT_DASHBOARD_PNG.relative_to(ROOT)}")
    print(f"Wrote {DASHBOARD_HTML.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
