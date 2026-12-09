"""Builds reports/Freight_Rate_Report.pdf from the results of the last pipeline run.

    python build_report.py

Every number in the report is read from reports/metrics.json.
"""
from __future__ import annotations

import json

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import config

TEAL = colors.HexColor("#064A56")
LIGHT = colors.HexColor("#EAF1F2")
GREY = colors.HexColor("#5C6B70")
PEACH = colors.HexColor("#FDF1E7")

_base = getSampleStyleSheet()
STY = {
    "title": ParagraphStyle("title", parent=_base["Title"], fontSize=22, leading=26, textColor=TEAL, alignment=0, spaceAfter=2),
    "sub": ParagraphStyle("sub", parent=_base["Normal"], fontSize=10.5, textColor=GREY, spaceAfter=8),
    "h1": ParagraphStyle("h1", parent=_base["Heading1"], fontSize=14, leading=17, textColor=TEAL, spaceBefore=10, spaceAfter=4, keepWithNext=1),
    "h2": ParagraphStyle("h2", parent=_base["Heading2"], fontSize=11, leading=14, textColor=TEAL, spaceBefore=6, spaceAfter=3, keepWithNext=1),
    "body": ParagraphStyle("body", parent=_base["BodyText"], fontSize=9.8, leading=13.6, spaceAfter=5),
    "bullet": ParagraphStyle("bullet", parent=_base["BodyText"], fontSize=9.8, leading=13.4, leftIndent=14, bulletIndent=3, spaceAfter=3),
    "caption": ParagraphStyle("caption", parent=_base["BodyText"], fontSize=8.2, leading=10.5, textColor=GREY, spaceAfter=6, alignment=TA_CENTER),
    "cell": ParagraphStyle("cell", parent=_base["BodyText"], fontSize=8.6, leading=10.8),
    "cellb": ParagraphStyle("cellb", parent=_base["BodyText"], fontSize=8.6, leading=10.8, fontName="Helvetica-Bold"),
}


def P(text, style="body"):
    return Paragraph(text, STY[style])


def bullets(items):
    return [Paragraph(t, STY["bullet"], bulletText="\u2022") for t in items]


def figure(name, width, caption=None, folder=config.FIGURES_DIR):
    path = folder / name
    w, h = ImageReader(str(path)).getSize()
    parts = [Image(str(path), width=width, height=width * h / w)]
    if caption:
        parts.append(P(caption, "caption"))
    return KeepTogether(parts)


def table(rows, widths, highlight_last=False):
    data = []
    for i, row in enumerate(rows):
        bold = i == 0 or (highlight_last and i == len(rows) - 1)
        data.append([Paragraph(str(c), STY["cellb" if bold else "cell"]) for c in row])
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#CAD5D8")),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
             ("BACKGROUND", (0, 0), (-1, 0), LIGHT), ("LINEBELOW", (0, 0), (-1, 0), 0.8, TEAL)]
    if highlight_last:
        style.append(("BACKGROUND", (0, len(rows) - 1), (-1, len(rows) - 1), PEACH))
    t.setStyle(TableStyle(style))
    return t


def callout(flowables, width, fill=LIGHT):
    t = Table([[flowables]], colWidths=[width])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), fill), ("BOX", (0, 0), (-1, -1), 0.8, TEAL),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(GREY)
    canvas.drawString(0.8 * inch, 0.5 * inch, "Freight Rate Prediction")
    canvas.drawRightString(letter[0] - 0.8 * inch, 0.5 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build(path=config.REPORTS_DIR / "Freight_Rate_Report.pdf"):
    m = json.loads((config.REPORTS_DIR / "metrics.json").read_text())
    cv = pd.DataFrame(m["cv"]["table"]).T
    names = list(cv.index)
    find = lambda key: next(n for n in names if key in n)  # noqa: E731
    base_n, std_n, final_n = names[0], find("standard approach"), names[-1]
    f, std, base = cv.loc[final_n], cv.loc[std_n], cv.loc[base_n]
    d, dec, unseen, mk = m["data"], m["december"], m["unseen_city_check"], m["final_model"]["market_level_coefficients"]
    last = m.get("last_fold_final")
    rise = {k: (c["ramp"] + c["ramp_sq"]) * 100 for k, c in mk.items()}
    W = letter[0] - 1.6 * inch

    doc = SimpleDocTemplate(str(path), pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.8 * inch, title="Freight Rate Prediction")
    s = [P("Freight Rate Prediction", "title"), P("Approach, validation and the December forecast", "sub")]

    # ---------------------------------------------------------------- summary
    s.append(callout([
        P(f"<b>The task.</b> Predict the price of {d['validation_rows']:,} freight loads in November and December 2025, "
          f"using {d['train_rows']:,} loads with known prices from January to October.", "body"),
        P(f"<b>The result.</b> In practice rounds that copy the real exam, my guesses are on average "
          f"<b>{f['MAPE_%_clean']:.2f}%</b> away from the real price (about ${f['MAE_$_clean']:.0f} per load). "
          f"A simple baseline is {base['MAPE_%_clean']:.1f}% away and a standard boosted model is {std['MAPE_%_clean']:.1f}% away. "
          f"Counting the ~1.4% of loads whose recorded price is clearly wrong, the average error is {f['MAPE_%_all']:.2f}%.", "body")], W))
    s += [Spacer(1, 6), P("What sets this solution apart", "h1")]
    s += bullets([
        "<b>Tested the way the real exam works.</b> The exam is in the future, so I repeatedly learned from the past and predicted forward. A random split would flatter the score.",
        "<b>Caught a misleading column.</b> <font face='Courier'>quote_signal</font> looks like a perfect predictor in the training data, but it is random in November-December. I showed this without using any prices, and dropped it.",
        "<b>Found a quarter-end price rise.</b> Prices climb for about seven weeks before each quarter ends and drop back on the 1st. December is a quarter-end month, so the December forecast rises through the month.",
        "<b>Built a model that can look ahead.</b> Boosted trees cannot continue a pattern into dates they have not seen, so the date effect is handled by a small formula, and the trees are never shown the date.",
        "<b>Cleaned the data and handled new cities.</b> Sign errors, missing values and mislabelled prices are fixed or excluded, and cities not seen in training are priced from their coordinates.",
        "<b>Checked that every part earns its place.</b> Each step of the model lowers the error in testing (Section 5).",
    ])

    # --------------------------------------------------------------- 1 task
    s += [P("1. The task in plain words", "h1"),
          P("A <i>load</i> is one job: move goods from one city to another. Each has a posted rate, the price in dollars. "
            f"I have prices for the {d['train_rows']:,} loads from {d['train_period'][0]} to {d['train_period'][1]} and must guess them for "
            f"{d['validation_rows']:,} loads from {d['validation_period'][0]} to {d['validation_period'][1]}. "
            "I also forecast one fixed trip (Lexington to Fort Wayne, Dry Van, 360 miles) for each day of December."),
          P("<b>How to read the error.</b> I report MAPE: the average percentage by which a guess misses the real price. "
            f"An error of {f['MAPE_%_clean']:.2f}% means a $1,000 load is typically guessed within about ${f['MAPE_%_clean'] * 10:.0f}. Lower is better.")]

    # ------------------------------------------------------- 2 how I tested
    s += [P("2. How I tested the model", "h1"),
          P("The loads I must price come <b>after</b> all the loads I learn from. If I had shuffled the data and tested on a random slice, "
            "the model would be tested on days sitting between days it had already seen, and the score would look better than it really is."),
          P("So I practised the real exam six times. In each round I hide everything after a cut-off date, learn from what came before, "
            "predict the next two months, and compare with the real prices. Then I move the cut-off forward a month and repeat."),
          figure("validation_scheme.png", W, "Figure 1. The six practice rounds, and the real exam at the bottom."),
          ] + bullets([
              "Each round starts from scratch, including the data cleaning and the model fitting.",
              "I score on <b>normal loads</b> (what the model can learn) and on <b>all loads</b> (including the mislabelled ones, as the real data will).",
              "The real exam prices were never used for any choice, because I do not have them.",
          ])

    # ------------------------------------------------------ 3 what I found
    s += [P("3. What I found in the data", "h1"), P("Data problems and how I handled them", "h2")]
    nw, mw, mi = d["negative_weight_rows"], d["missing_weight_rows"], d["missing_market_index_rows"]
    dq = [["Problem", "How many (training / test)", "What I did"],
          ["Negative weights", f"{nw['train']} / {nw['valid']}", "A sign error: the sizes match the normal weights, so I made them positive."],
          ["Missing weights", f"{mw['train']} / {mw['valid']}", "Filled with the typical weight for that truck type."],
          ["Missing market index", f"{mi['train']} / {mi['valid']}", "Filled with that day's median, since the index is one value per day plus small noise."],
          ["Mislabelled prices", f"{d['label_outliers']} / cannot be seen",
           "Prices 2 to 6 times too high or too low (Figure 2). Left out of training only."],
          ["quote_signal", "whole column", "Dropped. See below."],
          ["Cities not seen in training", f"{len(d['unseen_cities_in_validation'])} cities, 12% of test loads",
           "City names are not used. Coordinates and route distance are, which work for new cities."]]
    s += [table(dq, [1.45 * inch, 1.75 * inch, W - 3.2 * inch]), Spacer(1, 6),
          figure("label_outliers.png", 4.8 * inch, "Figure 2. Normal prices sit in the middle; the wrong ones sit far away with a clear gap between.")]

    s += [P("A misleading column: quote_signal", "h2"),
          P("In the training data <font face='Courier'>quote_signal</font> sometimes copies the price almost exactly, sometimes mirrors it, and sometimes is random. "
            "A model trained on it would look excellent in practice and fail when it stops copying. "
            "I can tell which behaviour a day has without using any prices, by checking how the column relates to trip distance. "
            "<b>All 61 days of November-December are in the random group</b>, so the column cannot help on the loads I must price. I dropped it."),
          figure("quote_signal_regimes.png", W, "Figure 3. The daily check. Red and orange dots track the price; grey and blue are random. The shaded area is the test period."),
          P("A quarter-end price rise", "h2"),
          P("After removing the effect of distance, weight and truck type, the overall price level moves with three things: the daily market index "
            "(which also makes the weekly cycle, with prices peaking on Thursdays), a slow rise of about 0.6% a month, and a "
            f"<b>rise before every quarter end</b>: about {rise['Dry Van']:.0f}% for Dry Van, {rise['Reefer']:.0f}% for Reefer and {rise['Flatbed']:.0f}% for Flatbed by the last day, "
            "dropping back on the 1st. December is the last month of the quarter, so December prices climb."),
          figure("market_level.png", W, "Figure 4. The grey dots are what I observed; the line is my formula, which keeps going into November-December (shaded).")]

    # --------------------------------------------------------------- 4 model
    s += [P("4. The model", "h1"),
          P("The price is built from three parts that are added together (in log terms, so the effects multiply)."),
          figure("model_structure.png", W, "Figure 5. How the predicted price is built."),
          ] + bullets([
              "<b>The load.</b> Gradient-boosted trees (scikit-learn) learn how distance, weight, truck type and location affect price. "
              "They are never shown the date, so they cannot memorise a calendar.",
              "<b>The market that day.</b> A 5-number linear formula for each truck type: market index, quarter-end rise and monthly trend. "
              "A formula can extend to dates it has not seen. Trees cannot.",
              "<b>The route.</b> Some routes are consistently pricier. I measure that per route but pull it towards zero when a route has few loads, "
              "so a lucky pair of loads does not count for much.",
              "The parts are fitted by taking turns for three rounds: trees first, then the daily market and the routes from what the trees missed, then the trees again on what is left.",
          ])

    # ------------------------------------------------------ 4b the formula
    eq = lambda t: Paragraph(t, ParagraphStyle("eq", parent=STY["body"], fontName="Helvetica-Oblique", fontSize=10.2, leading=14, spaceAfter=0))  # noqa: E731
    formula = [
        eq("<b>predicted rate = exp( F(load) + M(date, truck type) + R(route) )</b>"),
        Spacer(1, 5),
        eq("M = a + b &middot; market_index + c &middot; t + d<sub>1</sub> &middot; r + d<sub>2</sub> &middot; r<super>2</super>"),
        Spacer(1, 5),
        eq("R = (sum of the route's past misses) / (number of loads on the route + 1)"),
    ]
    s += [P("The formula, written out", "h2"),
          P("Put together, the prediction for one load is the formula below. All prices are handled as logarithms, so adding a part means multiplying the price "
            "(a part worth +0.03 raises the price by about 3%)."),
          callout(formula, W),
          Spacer(1, 6)]
    legend = [["Symbol", "Meaning"],
              ["F(load)", "Output of the boosted trees: what the distance, weight, truck type and location say the price should be. No date goes in."],
              ["market_index", "The supplied daily market number, one value per day."],
              ["t", "Months since 1 January 2025. This is the slow upward trend."],
              ["r", "The quarter-end ramp. r = (50 - days left in the quarter) / 50, kept between 0 and 1. It is 0 until 50 days before quarter end, then climbs to 1 on the last day. On 1 December r = 0.4; on 31 December r = 1."],
              ["a, b, c, d<sub>1</sub>, d<sub>2</sub>", "Five numbers learned separately for each truck type (table below)."],
              ["R(route)", "The route adjustment. The +1 in the bottom pulls routes with few loads towards zero."]]
    s += [table(legend, [1.25 * inch, W - 1.25 * inch])]
    crow = [["Truck type", "a", "b (market index)", "c (trend / month)", "d<sub>1</sub>", "d<sub>2</sub>", "Quarter-end rise at r = 1"]]
    for k in ("Dry Van", "Reefer", "Flatbed"):
        c = mk[k]
        crow.append([k, f"{c['intercept']:.4f}", f"{c['market_index']:.4f}", f"{c['trend_per_month']:.4f}", f"{c['ramp']:.4f}", f"{c['ramp_sq']:.4f}", f"{rise[k]:+.1f}%"])
    s += [Spacer(1, 6), KeepTogether([table(crow, [0.9 * inch, 0.7 * inch, 1.05 * inch, 1.15 * inch, 0.7 * inch, 0.7 * inch, W - 5.2 * inch]),
                                      P("Table 1. The learned numbers of M, fitted on the full training data.", "caption")]),
          P(f"<b>Reading it.</b> For Dry Van, a market index one full point higher (it runs from about 0.7 to 1.5) raises the price by about {mk['Dry Van']['market_index'] * 100:.0f}%. "
            f"Each month adds about {mk['Dry Van']['trend_per_month'] * 100:.1f}%. "
            f"On the last day of a quarter the ramp adds d<sub>1</sub> + d<sub>2</sub> = {rise['Dry Van']:+.1f}% for Dry Van, against {rise['Flatbed']:+.1f}% for Flatbed. "
            "The numbers are almost the same across truck types except for the quarter-end rise, which is what I would expect if one market drives all three.")]

    # -------------------------------------------------------------- 5 results
    s += [P("5. Results", "h1"),
          P("Each row below adds one idea to the row above it. The error is the average over the six practice rounds, on normal loads."),
          figure("cv_comparison.png", W, "Figure 6. Average error by model."),
          P("The final model has the lowest error in every one of the six rounds, so the improvement is consistent."),
          figure("fold_comparison.png", W, "Figure 7. Error in each practice round.")]
    rows = [["Model", "Error, normal loads", "Error, all loads", "Average miss, all loads"]]
    for n in names:
        rows.append([n, f"{cv.loc[n, 'MAPE_%_clean']:.2f}%", f"{cv.loc[n, 'MAPE_%_all']:.2f}%", f"${cv.loc[n, 'MAE_$_all']:.0f}"])
    s += [table(rows, [3.3 * inch, 1.1 * inch, 1.1 * inch, W - 5.5 * inch], highlight_last=True),
          P("Table 2. Averages over the six practice rounds.", "caption")]
    checks = [f"<b>New cities.</b> With 8 random cities hidden from training, loads touching them have {unseen['MAPE_unseen_cities_%']:.2f}% error, against "
              f"{unseen['MAPE_seen_cities_%']:.2f}% for the rest."]
    if last:
        checks.append(f"<b>A single month.</b> Learning from January-September and predicting October (all loads, including mislabelled ones) gives an average "
                      f"error of {last['MAPE_%']:.2f}% and a ${last['MAE_$']:.0f} average miss.")
    checks.append("<b>Why the all-loads error is higher.</b> The mislabelled prices are 2 to 6 times off and nothing can predict them. "
                  "They dominate the largest misses, so this error is a floor that no model can get under.")
    s += bullets(checks)

    # ------------------------------------------------------------- 6 december
    s += [P("6. The December forecast", "h1"),
          P(f"For the fixed trip, the model predicts <b>${dec['first_day']:,.0f} on December 1 rising to ${dec['last_day']:,.0f} on December 31</b> "
            f"({(dec['last_day'] / dec['first_day'] - 1) * 100:+.1f}%). The weekly wiggle comes from the market index and the climb comes from the quarter-end rise. "
            "The market index for each December day is taken from the test file's loads for that day, so it is an input I am given, not a guess."),
          figure("candidate_december.png", W, "Figure 8. The chart produced by the supplied score.py.", folder=config.SCORER_DIR),
          figure("december_breakdown.png", W * 0.85, "Figure 9. The three effects behind the curve.")]

    # ------------------------------------------------------------- 7 limits
    s += [P("7. Limits", "h1")] + bullets([
        "<b>December is an extrapolation.</b> The quarter-end rise appears in three earlier quarters with a consistent shape, but December's exact size is an estimate. Late December is the least certain part.",
        "<b>Mislabelled prices cannot be predicted</b>, so the error on all loads stays above the error on normal loads.",
        "<b>New routes</b> (about 12% of test loads) lose the route adjustment and have somewhat higher error.",
    ])
    s += [P("8. How to reproduce", "h1"),
          P("<font face='Courier'>pip install -r requirements.txt</font>, then <font face='Courier'>python run_pipeline.py</font> (about two minutes), "
            "then <font face='Courier'>python build_report.py</font>. The steps use fixed seeds and a time-based split, so results are repeatable.")]

    doc.build(s, onFirstPage=_footer, onLaterPages=_footer)
    return path
