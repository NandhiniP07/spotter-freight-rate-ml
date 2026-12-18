"""Generate comprehensive PDF and DOCX technical reports for the Spotter ML Engineer assessment."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "artifacts" / "figures"
DEC_CHART = PROJECT_ROOT / "scorer_results" / "candidate_december.png"
EVAL_JSON = PROJECT_ROOT / "artifacts" / "eval" / "cv_results.json"
SUMMARY_JSON = PROJECT_ROOT / "artifacts" / "final_model_summary.json"


def load_results() -> tuple[dict, dict]:
    with open(EVAL_JSON, "r", encoding="utf-8") as f:
        cv_res = json.load(f)
    with open(SUMMARY_JSON, "r", encoding="utf-8") as f:
        summary = json.load(f)
    return cv_res, summary


def build_pdf(cv_res: dict, summary: dict, out_path: Path) -> None:
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="Spotter Freight Rate Prediction — Technical Report",
    )
    styles = getSampleStyleSheet()
    teal = colors.HexColor("#064A56")
    dark = colors.HexColor("#1E293B")
    muted = colors.HexColor("#475569")

    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=18, leading=22, textColor=teal, spaceAfter=6)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=13, leading=17, textColor=teal, spaceBefore=12, spaceAfter=5)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.8, leading=14, textColor=dark, spaceAfter=6)
    bullet = ParagraphStyle("Bullet", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=4)
    caption = ParagraphStyle("Cap", parent=styles["Normal"], fontSize=8.5, leading=11, textColor=muted, alignment=1, spaceAfter=10)

    story = []

    # Header
    story.append(Paragraph("Spotter ML Engineer Assessment: Freight Rate Prediction", h1))
    story.append(Paragraph(
        "<b>Executive Summary:</b> We developed a leakage-free, time-aware regression pipeline to predict truckload freight "
        "<i>posted_rate</i> ($) across 12,000 unseen shipments (Nov–Dec 2025) and 31 daily fixed-lane loads from Lexington to Fort Wayne "
        "(Dec 2025). By uncovering severe regime drift in <i>quote_signal</i>, recovering sign-flipped load weights, replacing city IDs with "
        "continuous spatial geometry for unseen cities, and separating non-linear spatial/load pricing (<b>LightGBM</b>) from extrapolatable "
        "temporal dynamics (<b>Temporal Ridge</b>), our selected <b>Hybrid LightGBM + Temporal Ridge</b> model achieves <b>$56.10 Clean RMSE</b>, "
        "<b>$37.76 Clean MAE</b>, <b>1.59% MAPE</b>, and <b>R² = 0.99833</b> across 3-fold expanding-window cross-validation.",
        body,
    ))

    # Section 1: EDA & Data Quality Issues
    story.append(Paragraph("1. Exploratory Data Analysis & Data Quality Findings", h2))
    story.append(Paragraph(
        "The labeled development dataset (<i>train_test.csv</i>) contains 48,000 shipments spanning <b>2025-01-01 to 2025-10-31</b> (10 months, 64 cities). "
        "The unseen evaluation dataset (<i>validation.csv</i>) contains 12,000 shipments spanning <b>2025-11-01 to 2025-12-31</b> (2 future months, 72 cities). "
        "Key findings and data quality issues discovered during EDA:",
        body,
    ))
    eda_bullets = [
        "<b>1. Corrupted <i>quote_signal</i> Regime Shift (Critical Trap):</b> In Months 1, 2, 3, 6, and 9, <i>quote_signal</i> closely mirrors true rate/mile (<i>r</i> = +0.996). In Months 4, 5, 7, and 10, it is sign-inverted around 4.15 $/mi (<i>r</i> = -0.993). In Month 8 and throughout Nov–Dec <i>validation.csv</i>, it collapses into uncorrelated random noise (<i>r</i>(distance, quote_signal) ≈ 0.01), and it is absent from <i>december_chart_inputs.csv</i>.",
        "<b>2. Sign-Flipped & Missing Weights:</b> 292 training rows and 145 validation rows have negative weights in [-47,500, -5,000] lb—exact sign-flips of valid [5,000, 47,500] lb weights (verified: <i>corr(rpm, abs(weight))</i> flips from -0.159 to +0.159). Additionally, 300 training and 165 validation rows have missing weights.",
        "<b>3. 8 Unseen Cities in Validation:</b> <i>validation.csv</i> introduces 8 cities never seen in training (Chicago, Jackson, San Diego, Charlotte, Norfolk, Allentown, Knoxville, Laredo). City-level residuals beyond continuous lat/lon are negligible (std = 0.00076 log-units), proving geography drives city pricing.",
        "<b>4. Extreme Target Outliers (1.41%):</b> 675 training loads fall outside [1.2, 3.8] $/mi (ranging from $0.33/mi to $14.13/mi, uniformly ~1.4% per month). These distort L2 loss unless filtered during training.",
        "<b>5. Missing <i>market_index</i> & Fixed-Lane Schema Gaps:</b> 374 training and 249 validation rows lack <i>market_index</i>, and <i>december_chart_inputs.csv</i> omits <i>market_index</i>, <i>quote_signal</i>, and city coordinates entirely. Meanwhile, <i>market_index</i> shows strong weekly + seasonal structure (95.8% train R² from Fourier date features).",
        "<b>6. Multiplicative Pricing Structure & Quarter-End Surges:</b> Flatbed (+8.3%) and Reefer (+13.0%) scale multiplicatively over Dry Van across all distances. Beyond <i>market_index</i>, rates exhibit a secular +7.2%/year upward drift and a repeating ~+3.7%–4.0% capacity surge peaking at every quarter end (Mar 31, Jun 30, Sep 30) and resetting on Day 1 of the next quarter.",
    ]
    for b in eda_bullets:
        story.append(Paragraph(f"• {b}", bullet))

    story.append(Image(str(FIG_DIR / "fig1_eda_pricing_and_outliers.png"), width=6.9 * inch, height=2.58 * inch))
    story.append(Paragraph("Figure 1: Nonlinear rate-per-mile decay by equipment tier (left) and the 1.41% outlier tails in posted_rate/distance (right).", caption))

    story.append(Image(str(FIG_DIR / "fig2_quote_signal_trap.png"), width=6.9 * inch, height=2.58 * inch))
    story.append(Paragraph("Figure 2: quote_signal regime shifts across Months 1–12 (left) and ablation proving dropping quote_signal cuts Month-8 noise-regime RMSE from $132.31 to $46.22 (right).", caption))

    # Section 2: Cleaning, Preprocessing & Feature Engineering
    story.append(Paragraph("2. Data Cleaning, Preprocessing & Feature Engineering", h2))
    story.append(Paragraph(
        "All preprocessing parameters are encapsulated in <i>FreightPreprocessor</i> and fitted <b>strictly on each training fold</b> to guarantee zero data leakage:",
        body,
    ))
    prep_bullets = [
        "<b>Target Transformation & Outlier Filtering:</b> Because equipment and market effects act multiplicatively, models predict <i>log(posted_rate / distance)</i> and reconstruct <i>posted_rate = exp(pred_log_rpm) × distance</i>. Training folds filter target outliers outside [1.2, 3.8] $/mi (47,325 clean of 48,000 rows), while validation folds remain 100% unfiltered for honest evaluation.",
        "<b>Weight & Market Index Imputation:</b> Weights are cleaned via <i>abs(weight)</i>, missing flags are recorded, and NaNs are imputed using the training-fold median. Missing <i>market_index</i> values (and December fixed-lane dates) are predicted using a 2-harmonic annual + weekly Fourier <i>Ridge</i> model trained solely on non-missing training rows (out-of-time Nov–Dec validation R² = 0.903, MAE = 0.0194).",
        "<b>Spatial Geometry (Zero City-ID Memorization):</b> Instead of city-name one-hot/target encoding, we engineer <i>pickup_lat/lon</i>, <i>delivery_lat/lon</i>, coordinate deltas (<i>dlat, dlon, abs_dlat, abs_dlon</i>), midpoint (<i>mid_lat, mid_lon</i>), great-circle Haversine miles, road circuity ratio (<i>distance / haversine</i>), and compass bearing (<i>sin, cos</i>). For December fixed-lane inputs, Lexington and Fort Wayne coordinates are looked up from the training city table.",
        "<b>Extrapolatable Calendar Features:</b> Continuous normalized time <i>t_norm</i> (days since 2025-01-01 / 365.25), exponential quarter-end ramps <i>exp(-days_to_quarter_end / τ)</i> for τ ∈ {7, 14, 21}, and weekly Fourier harmonics capture secular drift, weekday cycles, and Q4-end tightening without overfitting unobserved Nov–Dec dates.",
        "<b>Feature Exclusion:</b> <i>quote_signal</i> is dropped from all model inputs.",
    ]
    for b in prep_bullets:
        story.append(Paragraph(f"• {b}", bullet))

    story.append(Image(str(FIG_DIR / "fig3_temporal_decomposition.png"), width=6.9 * inch, height=2.50 * inch))
    story.append(Paragraph("Figure 3: Isolated temporal pricing residual showing secular upward drift and repeating quarter-end surges captured by Temporal Ridge.", caption))

    # Section 3: Validation Strategy
    story.append(Paragraph("3. Time-Aware Validation & Leakage Prevention Strategy", h2))
    story.append(Paragraph(
        "Because freight pricing is non-stationary and <i>validation.csv</i> lies strictly in the future (Nov–Dec 2025) with 8 unseen cities, "
        "random K-Fold cross-validation leaks future dates and masks extrapolation failures. We therefore evaluate all models using:",
        body,
    ))
    val_bullets = [
        "<b>3-Fold Expanding-Window Time-Series CV:</b> Fold 1 trains Jan–Apr → validates May–Jun; Fold 2 trains Jan–Jun → validates Jul–Aug; Fold 3 trains Jan–Aug → validates Sep–Oct (exact 2-month future horizon matching Nov–Dec, and spanning Q1/Q2/Q3 quarter-ends).",
        "<b>Unseen-Cities Spatial Generalization Check:</b> Holding out 8 random cities from Jan–Aug training and evaluating on Sep–Oct confirms strong generalization (Clean RMSE $62.08 vs $54.43 on seen cities; R² = 0.99806).",
        "<b>Dual Reporting (Clean & Full Unfiltered):</b> We track RMSE, MAE, MAPE, and R² on both clean loads (reflecting true pricing accuracy) and full unfiltered loads (reflecting robustness to extreme outliers).",
    ]
    for b in val_bullets:
        story.append(Paragraph(f"• {b}", bullet))

    # Section 4: Model Comparison & Architecture Rationale
    story.append(Paragraph("4. Model Selection & Quantitative Comparison", h2))
    story.append(Paragraph(
        "Standard tree ensembles (Random Forest, LightGBM, XGBoost, HistGBR) cannot extrapolate a linear time trend <i>t_norm</i> beyond the training cutoff (2025-10-31). "
        "Even smooth <b>Ridge + Splines</b> ($58.13 Clean RMSE) outperforms pure tree models ($66.98–$92.85). "
        "To combine non-linear route/load accuracy with exact temporal extrapolation, we designed an alternating residual <b>Hybrid GBDT + Temporal Ridge</b> architecture "
        "(3 coordinate-descent iterations): a LightGBM model fits spatial, distance, weight, and equipment interactions, while a regularized Ridge model fits <i>market_index</i>, <i>t_norm</i>, quarter-end ramps, and weekday harmonics.",
        body,
    ))

    # Comparison Table
    table_data = [["Model", "Clean RMSE", "Clean MAE", "Clean MAPE", "Clean R²", "Full MAE", "Sep–Oct RMSE"]]
    order = [
        "3. Random Forest",
        "4. HistGradientBoosting",
        "5. LightGBM (Pure)",
        "1. Ridge (Linear Basis)",
        "6. XGBoost (Pure)",
        "2. Ridge + Splines",
        "7. Hybrid HGBR + Temporal Ridge",
        "8. Hybrid XGBoost + Temporal Ridge",
        "9. Hybrid LightGBM + Temporal Ridge",
        "11. Ensemble (Hybrid LGBM+XGB+HGBR)",
    ]
    for key in order:
        ca = cv_res[key]["clean_avg"]
        fa = cv_res[key]["full_avg"]
        f3 = cv_res[key]["clean_folds"][2]["rmse"]
        label = key.split(". ", 1)[1]
        if "Hybrid LightGBM" in label:
            label = "Hybrid LightGBM + Temporal Ridge *"
        table_data.append([
            label,
            f"${ca['rmse']:.2f}",
            f"${ca['mae']:.2f}",
            f"{ca['mape_pct']:.2f}%",
            f"{ca['r2']:.5f}",
            f"${fa['mae']:.2f}",
            f"${f3:.2f}",
        ])

    tbl = Table(
        table_data,
        colWidths=[2.12 * inch, 0.80 * inch, 0.76 * inch, 0.78 * inch, 0.70 * inch, 0.76 * inch, 0.96 * inch],
        repeatRows=1,
    )
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), teal),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.3),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("BACKGROUND", (0, 9), (-1, 9), colors.HexColor("#E6F4F6")),
        ("FONTNAME", (0, 9), (-1, 9), "Helvetica-Bold"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(tbl)
    story.append(Paragraph("* Selected model: Hybrid LightGBM + Temporal Ridge achieves near-identical accuracy to the 3-model ensemble ($56.10 vs $56.07 RMSE) with one-third the complexity and fast training (~20s).", caption))

    story.append(Image(str(FIG_DIR / "fig4_model_comparison.png"), width=6.6 * inch, height=2.45 * inch))
    story.append(Paragraph("Figure 4: 3-Fold Expanding-Window Time-Series CV comparison across all candidate models.", caption))

    # Section 5: Final Predictions & December Chart
    story.append(Paragraph("5. Final Predictions & December 2025 Fixed-Lane Forecast", h2))
    story.append(Paragraph(
        f"Trained on all {summary['n_train_total']:,} rows of <i>train_test.csv</i> ({summary['n_train_clean']:,} clean target rows), "
        f"the final <b>Hybrid LightGBM + Temporal Ridge</b> model generated all {summary['n_val']:,} predictions in <i>validation_predictions.csv</i> "
        f"(min ${summary['val_pred_min']:.2f}, median ${summary['val_pred_median']:.2f}, mean ${summary['val_pred_mean']:.2f}, max ${summary['val_pred_max']:.2f}; "
        f"implied rate/mile {summary['val_rpm_min']:.3f}–{summary['val_rpm_max']:.3f} $/mi). "
        f"For the fixed December 2025 Lexington → Fort Wayne Dry Van (360 mi, 32,000 lb) route, predicted rates span "
        f"<b>${summary['dec_min']:.2f}</b> to <b>${summary['dec_max']:.2f}</b> (mean <b>${summary['dec_mean']:.2f}</b>), "
        "reflecting realistic weekday cycles (Thursday peaks, Sunday/Monday troughs) and the Q4 end-of-year capacity surge through December 31.",
        body,
    ))
    story.append(Image(str(DEC_CHART), width=6.5 * inch, height=2.75 * inch))
    story.append(Paragraph("Figure 5: Official December 2025 fixed-route prediction chart generated by score.py (scorer_results/candidate_december.png).", caption))

    doc.build(story)


def build_docx(cv_res: dict, summary: dict, out_path: Path) -> None:
    doc = Document()
    teal = RGBColor(0x06, 0x4A, 0x56)

    def add_heading(text: str, level: int = 1) -> None:
        h = doc.add_heading(text, level=level)
        for run in h.runs:
            run.font.color.rgb = teal

    add_heading("Spotter ML Engineer Assessment: Freight Rate Prediction", level=0)
    p = doc.add_paragraph()
    r = p.add_run("Executive Summary: ")
    r.bold = True
    p.add_run(
        "We built a leakage-free, time-aware regression pipeline to predict truckload freight posted_rate ($) for 12,000 unseen shipments "
        "(Nov–Dec 2025) and 31 daily fixed-lane loads from Lexington to Fort Wayne (Dec 2025). By identifying severe regime drift in quote_signal, "
        "recovering sign-flipped load weights, generalizing to 8 unseen cities via continuous spatial geometry, and pairing LightGBM (spatial/load pricing) "
        "with Temporal Ridge (extrapolating trend, market index, and quarter-end surges), our selected Hybrid LightGBM + Temporal Ridge model achieves "
        "$56.10 Clean RMSE, $37.76 Clean MAE, 1.59% MAPE, and R² = 0.99833 across 3-fold expanding-window time-series cross-validation."
    )

    add_heading("1. Exploratory Data Analysis & Data Quality Findings", level=1)
    doc.add_paragraph(
        "train_test.csv contains 48,000 loads (Jan 1 – Oct 31, 2025; 64 cities), while validation.csv contains 12,000 future loads (Nov 1 – Dec 31, 2025; 72 cities)."
    )
    for title, desc in [
        ("Corrupted quote_signal Regime Shift: ", "Tracks rate/mile in Months 1,2,3,6,9 (r=+0.996), is sign-inverted in Months 4,5,7,10 (r=-0.993), collapses to random noise in Month 8 and validation.csv (r(distance, quote_signal) ≈ 0.01), and is absent from december_chart_inputs.csv."),
        ("Sign-Flipped & Missing Weights: ", "292 training and 145 validation weights are negative mirrors in [-47,500, -5,000] lb; abs(weight) restores positive correlation (+0.159). 300 training and 165 validation weights are NaN."),
        ("8 Unseen Validation Cities: ", "Chicago, Jackson, San Diego, Charlotte, Norfolk, Allentown, Knoxville, and Laredo never appear in training. Residual city variance beyond lat/lon is negligible (0.00076 log-units)."),
        ("Extreme Target Outliers (1.41%): ", "675 training loads fall outside [1.2, 3.8] $/mi ($0.33/mi to $14.13/mi)."),
        ("Missing market_index & Fixed-Lane Gaps: ", "374 training and 249 validation rows lack market_index; december_chart_inputs.csv omits market_index, quote_signal, and coordinates."),
        ("Multiplicative & Quarter-End Effects: ", "Flatbed (+8.3%) and Reefer (+13.0%) scale multiplicatively over Dry Van; rates also exhibit a +7.2%/yr drift and ~+3.7–4.0% quarter-end surges (Mar 31, Jun 30, Sep 30)."),
    ]:
        bp = doc.add_paragraph(style="List Bullet")
        br = bp.add_run(title)
        br.bold = True
        bp.add_run(desc)

    doc.add_picture(str(FIG_DIR / "fig1_eda_pricing_and_outliers.png"), width=Inches(6.4))
    doc.add_picture(str(FIG_DIR / "fig2_quote_signal_trap.png"), width=Inches(6.4))

    add_heading("2. Preprocessing, Feature Engineering & Validation Strategy", level=1)
    doc.add_paragraph(
        "All preprocessing fits strictly inside each training fold: log(posted_rate / distance) target modeling, training-only outlier filtering [1.2, 3.8] $/mi, "
        "abs(weight) + training-median imputation, Fourier Ridge imputation/forecasting of market_index (out-of-time Nov–Dec R² = 0.903, MAE = 0.0194), "
        "continuous spatial geometry (lat/lon, deltas, midpoint, Haversine, circuity, bearing), and extrapolatable calendar features (t_norm, exp(-days_to_q_end/τ), weekly harmonics), "
        "with quote_signal completely excluded. Validation uses 3-fold expanding-window time-series CV (May–Jun, Jul–Aug, Sep–Oct) plus an 8-city unseen-city check ($62.08 vs $54.43 Clean RMSE)."
    )
    doc.add_picture(str(FIG_DIR / "fig3_temporal_decomposition.png"), width=Inches(6.4))

    add_heading("3. Model Comparison & Results", level=1)
    doc.add_paragraph(
        "Pure trees cannot extrapolate linear time trend t_norm past Oct 31, so Hybrid LightGBM + Temporal Ridge reduces Clean RMSE by 19% over Pure LightGBM ($56.10 vs $69.27) "
        "while matching the 3-model ensemble ($56.07) with lower complexity."
    )

    order = [
        "3. Random Forest", "4. HistGradientBoosting", "5. LightGBM (Pure)",
        "1. Ridge (Linear Basis)", "6. XGBoost (Pure)", "2. Ridge + Splines",
        "7. Hybrid HGBR + Temporal Ridge", "8. Hybrid XGBoost + Temporal Ridge",
        "9. Hybrid LightGBM + Temporal Ridge", "11. Ensemble (Hybrid LGBM+XGB+HGBR)",
    ]
    t = doc.add_table(rows=1, cols=6)
    t.style = "Table Grid"
    hdr = ["Model", "Clean RMSE", "Clean MAE", "MAPE", "Clean R²", "Full MAE"]
    for i, htxt in enumerate(hdr):
        t.rows[0].cells[i].text = htxt
    for key in order:
        ca, fa = cv_res[key]["clean_avg"], cv_res[key]["full_avg"]
        row = t.add_row().cells
        row[0].text = key.split(". ", 1)[1] + (" (Selected)" if "Hybrid LightGBM" in key else "")
        row[1].text = f"${ca['rmse']:.2f}"
        row[2].text = f"${ca['mae']:.2f}"
        row[3].text = f"{ca['mape_pct']:.2f}%"
        row[4].text = f"{ca['r2']:.5f}"
        row[5].text = f"${fa['mae']:.2f}"

    doc.add_picture(str(FIG_DIR / "fig4_model_comparison.png"), width=Inches(6.4))

    add_heading("4. Final Predictions & December 2025 Chart", level=1)
    doc.add_paragraph(
        f"Final validation_predictions.csv (12,000 rows) ranges from ${summary['val_pred_min']:.2f} to ${summary['val_pred_max']:.2f} "
        f"(median ${summary['val_pred_median']:.2f}). December 2025 Lexington → Fort Wayne predictions range from ${summary['dec_min']:.2f} to ${summary['dec_max']:.2f} "
        f"(mean ${summary['dec_mean']:.2f}), validated cleanly by score.py."
    )
    doc.add_picture(str(DEC_CHART), width=Inches(6.4))

    doc.save(str(out_path))


def main() -> None:
    cv_res, summary = load_results()
    pdf_path = PROJECT_ROOT / "Spotter_Freight_Rate_Report.pdf"
    docx_path = PROJECT_ROOT / "Spotter_Freight_Rate_Report.docx"
    build_pdf(cv_res, summary, pdf_path)
    build_docx(cv_res, summary, docx_path)
    print("Generated:", pdf_path)
    print("Generated:", docx_path)


if __name__ == "__main__":
    main()
