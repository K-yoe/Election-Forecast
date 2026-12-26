"""Build the detailed Word report from the committed forecast artifacts."""

import json
import pathlib

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = pathlib.Path(__file__).resolve().parents[1]
ASSETS = ROOT / "outputs" / "report_assets"
OUT = ROOT / "outputs" / "forecast" / "PRN-Melaka-2026-forecast-report.docx"
DATA = json.loads((ASSETS / "report_data.json").read_text(encoding="utf-8"))

NAVY = RGBColor(0x1F, 0x3B, 0x5C)
GREY = RGBColor(0x59, 0x59, 0x59)
CAMPS = ["MUAFAKAT", "PH", "BERSATU", "BERSAMA", "OTHER"]
SHORT = {"MUAFAKAT": "M", "PH": "P", "BERSATU": "Be", "BERSAMA": "Bm", "OTHER": "O"}


def style_document(document):
    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    for level, size in ((1, 15), (2, 12.5), (3, 11)):
        style = document.styles[f"Heading {level}"]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = NAVY
        style.paragraph_format.space_before = Pt(14 if level == 1 else 10)
        style.paragraph_format.space_after = Pt(4)


def shade(cell, hex_colour):
    element = OxmlElement("w:shd")
    element.set(qn("w:val"), "clear")
    element.set(qn("w:fill"), hex_colour)
    cell._tc.get_or_add_tcPr().append(element)


def table(document, headers, rows, widths=None, font=8.5, header_fill="1F3B5C", align_numeric=True):
    doc_table = document.add_table(rows=1, cols=len(headers))
    doc_table.style = "Table Grid"
    doc_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for index, header in enumerate(headers):
        cell = doc_table.rows[0].cells[index]
        cell.text = ""
        run = cell.paragraphs[0].add_run(header)
        run.bold = True
        run.font.size = Pt(font)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade(cell, header_fill)
    for row in rows:
        cells = doc_table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = ""
            paragraph = cells[index].paragraphs[0]
            run = paragraph.add_run(str(value))
            run.font.size = Pt(font)
            if align_numeric and index > 0:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if widths:
        for row in doc_table.rows:
            for index, width in enumerate(widths):
                row.cells[index].width = Cm(width)
    document.add_paragraph()
    return doc_table


def picture(document, name, width=16.0, caption=None):
    path = ASSETS / name
    if not path.exists():
        raise SystemExit(f"missing chart {path}")
    document.add_picture(str(path), width=Cm(width))
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if caption:
        run = document.add_paragraph().add_run(caption)
        run.italic = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = GREY
        document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def kv_paragraph(document, label, value):
    paragraph = document.add_paragraph()
    run = paragraph.add_run(label)
    run.bold = True
    paragraph.add_run(value)
    return paragraph


def build():
    document = Document()
    style_document(document)
    section = document.sections[0]
    section.left_margin = section.right_margin = Cm(2.0)
    section.top_margin = section.bottom_margin = Cm(2.0)

    run_block = DATA["run"]
    majority = DATA["majority"]
    expected = majority["expected_seats"]
    seats = DATA["seats"]
    diag = DATA["diagnostics"]

    # ---------------- cover
    document.add_paragraph()
    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("PRN Melaka 2026")
    run.bold = True
    run.font.size = Pt(30)
    run.font.color.rgb = NAVY
    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("Probabilistic seat forecast for 14 November 2026")
    run.font.size = Pt(15)
    run.font.color.rgb = GREY
    document.add_paragraph()
    picture(document, "chart_seat_distribution.png", width=15.5)
    cover_rows = [
        ("Polling day", "Saturday 14 November 2026"),
        ("Forecast frozen by", "Friday 13 November 2026, 23:59 MYT"),
        ("Seats", "28 state assembly (DUN) seats"),
        ("Simulation", f"{run_block['draws']:,} draws, seed {run_block['seed']}"),
        ("Model", "Bayesian group support, 2021 fit, then scenario simulation"),
        ("Status", "Pre-freeze draft, private until polls close"),
    ]
    for label, value in cover_rows:
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(f"{label}: ")
        run.bold = True
        paragraph.add_run(value)
    footnote = document.add_paragraph()
    footnote.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footnote.add_run(
        "Produced in a parliamentary office; that affiliation is disclosed here and the "
        "project is kept separate from office channels.")
    run.italic = True
    run.font.size = Pt(8.5)
    run.font.color.rgb = GREY
    document.add_page_break()

    # ---------------- executive summary
    document.add_heading("1. Executive summary", level=1)
    document.add_paragraph(
        "The forecast gives the probability that each camp wins each of Melaka's 28 seats, and "
        "from those probabilities the distribution of seats and the chance that any camp reaches "
        "the 15-seat majority. It reports probabilities and intervals, never a prediction that a "
        "camp will win.")
    headline = [
        ("MUAFAKAT expected seats", f"{expected['MUAFAKAT']:.1f} of 28"),
        ("PH expected seats", f"{expected['PH']:.1f} of 28"),
        ("Probability MUAFAKAT reaches 15 seats", f"{100 * majority['P_MUAFAKAT>=15']:.1f}%"),
        ("Probability PH reaches 15 seats", f"{100 * majority['P_PH>=15']:.1f}%"),
        ("Probability PH + BERSATU reaches 15", f"{100 * majority['P_PH+BERSATU>=15']:.1f}%"),
        ("Probability no camp reaches 15", f"{100 * majority['P_no_camp>=15']:.1f}%"),
    ]
    table(document, ["Outcome", "Forecast"], headline, widths=[10.5, 5.5], font=9.5)

    document.add_paragraph(
        f"MUAFAKAT is the fusion of the two coalitions that governed Melaka from 2020 to 2021 "
        f"(BN and PN). The simulation puts it on {expected['MUAFAKAT']:.1f} seats with an 80% "
        f"interval of {DATA['counts_summary']['p10']:.0f} to {DATA['counts_summary']['p90']:.0f}; "
        f"PH is on {expected['PH']:.1f}. In the 28-seat assembly a camp needs 15 seats to govern, "
        f"so the central question is whether MUAFAKAT reaches 15. It does in "
        f"{100 * majority['P_MUAFAKAT>=15']:.1f}% of draws. Three of the four scenarios put it near "
        f"certainty; the weakest (weak_transfer) expects {DATA['scenarios'][3]['MUAFAKAT']:.1f} seats "
        f"and carries most of the chance that it falls short.")
    document.add_paragraph(
        "Read the probabilities as conditional on the model. The draws combine posterior uncertainty, "
        "scenario uncertainty, seat-level noise and, since 11 November, two terms added after the first "
        "run (99.5%) was judged too confident: a shared statewide error with a standard deviation of 7.5 "
        "points, the size of the 2018 to 2021 backtest's statewide miss, and a share of 2021 BN voters "
        "who do not follow BN into the pact. Neither was pre-registered; both are recorded in the "
        "decision log. They still do not cover every way the model can be wrong: in that backtest the "
        "expected seat counts were 12.5 seats away in total, about 6 seats misplaced with 21 of 28 "
        f"called correctly. Seat noise sigma is {run_block['sigma_seat']:.3f}.")

    # ---------------- probabilities by seat
    document.add_heading("2. Win probability, seat by seat", level=1)
    document.add_paragraph(
        "Each bar is one seat. Lengths show the probability that each camp wins; the label gives the "
        "seat and its current leader. Seats are ranked from the most settled for the pact to the most "
        "settled for PH.")
    picture(document, "chart_seat_probabilities.png", width=16.0,
            caption="Win probability by seat. Same colour for each camp throughout the report.")

    document.add_heading("3. The full seat table", level=1)
    document.add_paragraph(
        "Stands shows which camps fielded a candidate (M = MUAFAKAT, P = PH, Be = BERSATU, "
        "Bm = BERSAMA, O = OTHER). P(...) is the probability that camp wins. The share column is the "
        "leader's median vote share with its own 80% interval; per-camp intervals are not a joint "
        "region, so the shares in a seat do not add up to 100.")
    headers = ["Seat", "Stands", "P(M)", "P(PH)", "P(Be)", "P(Bm)", "P(O)", "Leader", "Share (80%)", "Rating"]
    rows = []
    for seat in seats:
        rows.append([
            seat["seat"],
            "".join(SHORT[camp] + " " for camp in CAMPS if camp in seat["stands"].split()).strip(),
            *[f"{100 * seat['P'][camp]:.0f}%" if seat['P'][camp] >= 0.005 else "<1%" for camp in CAMPS],
            seat["leader"],
            f"{seat['share']:.2f} ({seat['p10']:.2f}-{seat['p90']:.2f})",
            seat["rating"],
        ])
    table(document, headers, rows, widths=[1.35, 1.6, 1.1, 1.1, 1.0, 1.0, 0.9, 2.0, 2.6, 1.5], font=7.5)
    counts = {}
    for seat in seats:
        counts[seat["rating"]] = counts.get(seat["rating"], 0) + 1
    document.add_paragraph(
        "Ratings use the plan's scale on the leading camp's probability: Safe at or above 0.95, "
        "Likely 0.80 to 0.95, Lean 0.60 to 0.80, Toss-up below 0.60. This run gives "
        + ", ".join(f"{label} {count}" for label, count in sorted(counts.items(), key=lambda kv: -kv[1]))
        + " of 28.")

    # ---------------- scenarios
    document.add_heading("4. Scenarios and what drives the answer", level=1)
    document.add_paragraph(
        "Four scenarios are simulated in equal proportion: base (the pact works roughly as in recent "
        "state polls), consolidation (strong Malay consolidation behind the pact), weak_transfer "
        "(friction in the pact, non-Malay voters mobilise) and abstention (non-Malay voters stay home "
        "rather than switch). Their parameters were fixed in config/scenarios.yaml and shown to the "
        "project owner before any seat output was produced.")
    picture(document, "chart_scenarios.png", width=16.0,
            caption="Expected seats per scenario. Every scenario clears the 15-seat line.")
    scenario_rows = [
        [row["scenario"].capitalize(), f"{row['MUAFAKAT']:.1f}", f"{row['PH']:.1f}"]
        for row in DATA["scenarios"]
    ]
    table(document, ["Scenario", "MUAFAKAT seats", "PH seats"], scenario_rows, widths=[6.0, 5.0, 5.0])

    check_rows = []
    for row in DATA["scenario_check"]:
        check_rows.append([
            str(row["scenario"]).capitalize(),
            f"{row['MUAFAKAT_med']:.1f} ({row['MUAFAKAT_p10']:.1f}-{row['MUAFAKAT_p90']:.1f})",
            f"{row['PH_med']:.1f} ({row['PH_p10']:.1f}-{row['PH_p90']:.1f})",
            f"{row['MalayMuafakat_med']:.1f}",
        ])
    document.add_paragraph(
        "Before the simulation ran, a scenario predictive check was reviewed: it prints the statewide "
        "camp shares each scenario implies, without producing seat output. Those statewide results are "
        "the table below. For reference, BN and PN together took 62.7% of the vote in 2021 and about "
        "86% of Malay support.")
    table(document, ["Scenario", "MUAFAKAT statewide % (80%)", "PH statewide % (80%)",
                     "Malay support for MUAFAKAT %"],
          check_rows, widths=[3.4, 5.2, 4.4, 4.0], font=8)

    document.add_paragraph(
        "The tornado chart varies one assumption at a time from its 10th to its 90th percentile with "
        "everything else at the median, and shows the effect on expected MUAFAKAT seats. The scenario "
        "choice dominates, followed by the shared statewide error. In the base scenario no single "
        "parameter moves the majority probability off near-certainty; the risk in the headline comes "
        "from combinations, mostly inside weak_transfer, so the chart is drawn on seats.")
    picture(document, "chart_tornado_original.png", width=16.0,
            caption="Tornado: which assumption moves the answer. Dotted line marks the 15-seat majority.")

    # ---------------- model
    document.add_heading("5. How the forecast is built", level=1)
    for text in [
        "Group support: a Bayesian Dirichlet model estimates, for Malay, Chinese and Indian voters, "
        "the share supporting each 2021 bloc. It is fitted on 2021 seat shares, excluding blocs that "
        "did not stand in a seat rather than treating absence as near-zero support.",
        "From 2021 blocs to 2026 camps: a scenario lambda decides how much of the 2021 PN vote follows "
        "the pact. MUAFAKAT takes BN plus lambda times PN; BERSATU keeps the rest. PH and OTHER map "
        "directly; BERSAMA enters as its own layer.",
        "Seat change: group swings are applied on a log-ratio scale with PH as the reference, turned "
        "into a seat-level change through each seat's ethnic mix, added to that seat's 2021 result, and "
        "drawn with seat noise. Camps that did not stand hand their share on by a pre-registered rule, "
        "with an abstain component.",
        "Simulation: 10,000 draws mixing the four scenarios equally, resampling the posterior each "
        "draw. The winner is the camp with the largest simulated share in each seat.",
    ]:
        document.add_paragraph(text, style="List Bullet")

    document.add_heading("Estimated group support, 2021", level=2)
    picture(document, "chart_group_support.png", width=15.0,
            caption="Posterior mean of each group's support. PH is the reference camp of the swing.")
    support_rows = []
    for group, cells in diag["support"].items():
        support_rows.append([group, *[f"{cell[0]:.1f} ({cell[1]:.1f}-{cell[2]:.1f})" for cell in cells]])
    table(document, ["Group", "BN", "PH", "PN", "OTHER"], support_rows,
          widths=[3.2, 3.6, 3.6, 3.6, 3.2], font=8.5)
    document.add_paragraph(
        f"Dirichlet concentration kappa is {diag['kappa']:.1f} (90% interval {diag['kappa_low']:.1f} to "
        f"{diag['kappa_high']:.1f}). The Chinese row is close to total support for PH, which is the "
        "known over-sharpening of ecological inference rather than a finding; the Indian row carries "
        "wide intervals because that group is under 6% of voters, which is correct rather than a defect.")

    document.add_heading("Model diagnostics", level=2)
    diagnostics_rows = [
        ["R-hat (all parameters)", f"{diag['r_hat']:.4f}", "below 1.01"],
        ["Effective sample size, bulk", f"{diag['ess']}", "above 400"],
        ["Divergences", diag["divergences"], "under 1% of draws"],
        ["Pareto k above threshold", diag["pareto"], "0 of 28 seats"],
        ["Posterior predictive error", f"{diag['ppc_mae']:.1f} points", "standing cells"],
        ["Correlation, Malay share vs seat error", f"{diag['corr']:+.3f}", "near 0 means no bias"],
        ["Seat residual SD", f"{diag['sigma']:.4f}", "simulator noise"],
    ]
    table(document, ["Check", "Observed", "Threshold"], diagnostics_rows,
          widths=[7.0, 4.0, 5.5], font=9)

    document.add_heading("Model selection: the gate, and its limits", level=2)
    gate_rows = []
    for row in DATA["gate"]:
        gate_rows.append([row["rung"], f"{row['brier']:.4f}", f"{row['log_loss']:.4f}",
                          f"{row['seat_error']:.3f}", f"{row['reliability']:.4f}"])
    table(document, ["Rung (2018 to 2021)", "Brier", "Log loss", "Seat error", "Reliability"],
          gate_rows, widths=[6.4, 2.6, 2.6, 2.6, 3.0], font=8.5)
    document.add_paragraph(
        "The Bayesian rung was selected by the pre-registered rule: at the common sigma it was 0.0019 "
        "Brier behind the regression fallback, inside the 0.01 margin, with the better calibration. "
        "That margin is inside the simulation noise, and the comparison changes sign with the draw "
        "count and with the seed, so the two rungs are indistinguishable on this backtest. A second "
        "erratum matters here: under the registered single-group swing the fallback's gate score does "
        "not depend on the estimated group support at all. Neither errata changes the forecast "
        "probabilities, which are robust across rungs; both are recorded in docs/decisions.md, and "
        "whoever reads the gate table should not read it as evidence that the Bayesian model is better.")
    if DATA["gate_sensitivity"]:
        sensitivity_rows = [[row["draws"], row["seed"], f"{row['brier_diff']:+.4f}",
                             f"{row['rel_r4'] - row['rel_r3']:+.4f}",
                             "passes" if row["condition3"] else "fails"]
                            for row in DATA["gate_sensitivity"]]
        table(document, ["Draws", "Seed", "Brier difference", "Reliability difference", "Condition 3"],
              sensitivity_rows, widths=[3.0, 2.4, 4.2, 4.4, 3.0], font=9)

    # ---------------- limitations
    document.add_heading("6. Limitations and disclosure", level=1)
    for text in [
        "Small sample: about 56 boundary-consistent seat results across three different coalition "
        "systems, and only one Melaka backtest shares today's boundaries. The backtest is a sanity "
        "check, not proof.",
        "Ethnic composition is mostly a census proxy, not the voter roll. The census covers citizens "
        "of all ages and overstates the Malay share of voters in mixed seats by 6 to 12 points against "
        "the three seats where roll figures exist.",
        "Ecological inference overstates how sharply groups split; the Indian estimates are weakly "
        "identified at about 5.7% of voters.",
        "The 2021 electorate was younger and smaller: 2021 was a low-turnout election before Undi18 "
        "and automatic registration, and the electorate has grown about 39%. One set of group shares "
        "is used for every year.",
        "No Melaka-specific opinion poll exists, so the scenario parameters carry the forecast. The "
        "tornado chart shows how much each one matters.",
        "The intervals do not include model error. Expectations should be calibrated on the backtest, "
        "not on the 80% intervals.",
        "Postal voters (military and police) cluster in seats such as Sungai Udang, which a single "
        "statewide transfer rule cannot capture.",
    ]:
        document.add_paragraph(text, style="List Bullet")
    document.add_paragraph(
        "Disclosure: this project was produced in a parliamentary office. That affiliation is "
        "disclosed in any write-up, and the work is kept separate from office channels so that it is "
        "not read as an office or party position. Every camp receives the same neutral presentation.")
    document.add_paragraph(
        "Publication: it was not established whether Malaysian law or SPR rules restrict publishing an "
        "election forecast during the campaign or on polling day. Until that is checked, this forecast "
        "stays private in the tagged commit and is published, with its hash, only after polls close on "
        "14 November 2026.")

    # ---------------- reproducibility
    document.add_heading("7. Reproducibility", level=1)
    kv_paragraph(document, "Repository: ", "K-yoe/election-forecast, branch day3-bayes")
    kv_paragraph(document, "Forecast inputs: ", "MECo pinned at commit ffb0712; DOSM Census 2020 by DUN, "
                                                "plus voter-roll figures for N.14, N.15 and N.16")
    kv_paragraph(document, "Posterior: ", f"sha256 {run_block.get('trace_sha256', 'recorded in run.json')}"
                                         f" ({run_block.get('trace_path', 'trace.nc')})")
    kv_paragraph(document, "Simulation: ", f"{run_block['draws']:,} draws, seed {run_block['seed']}, "
                                          f"seat noise sigma {run_block['sigma_seat']:.4f}, "
                                          f"mixture weights {run_block['mixture_weights']}")
    kv_paragraph(document, "Commands: ", "python scripts/01_ingest.py; python scripts/02_baselines.py; "
                                         "python scripts/03_fit_bayes.py main; python scripts/03_fit_bayes.py gate; "
                                         "python scripts/04_simulate.py --draws 10000 --seed 2026 --report")
    document.add_paragraph(
        "The committed CSVs reproduce byte for byte from that seed, and the report is generated from "
        "them, so the numbers in this document can be regenerated without the one-hour refit only if "
        "the posterior trace is available.")

    footer = section.footer.paragraphs[0]
    footer.text = "PRN Melaka 2026 seat forecast - pre-freeze draft, 11 November 2026"
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in footer.runs:
        run.font.size = Pt(8)
        run.font.color.rgb = GREY

    document.core_properties.title = "PRN Melaka 2026 seat forecast"
    document.core_properties.subject = "Probabilistic seat forecast for 14 November 2026"
    document.core_properties.author = "PRN Melaka forecast project"
    document.save(OUT)
    return OUT


if __name__ == "__main__":
    path = build()
    print("wrote", path)
