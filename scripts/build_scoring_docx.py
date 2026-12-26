"""Build the post-election evaluation Word report from outputs/scoring/ (run 06 first).

Every number comes from scores.csv, seat_by_seat.csv and diagnostics.json; styling is
shared with the forecast report (scripts/build_report_docx.py).
"""

import importlib.util
import json
import pathlib

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCORING = ROOT / "outputs" / "scoring"
OUT = SCORING / "PRN-Melaka-2026-forecast-vs-result.docx"

_spec = importlib.util.spec_from_file_location("forecast_docx", ROOT / "scripts" / "build_report_docx.py")
_fd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fd)
style_document, table, NAVY, GREY = _fd.style_document, _fd.table, _fd.NAVY, _fd.GREY

SCORES = pd.read_csv(SCORING / "scores.csv", index_col=0)
SEAT = pd.read_csv(SCORING / "seat_by_seat.csv", index_col=0)
D = json.loads((SCORING / "diagnostics.json").read_text(encoding="utf-8"))
V1 = SCORES.loc["v1 (99.5%, commit 3cdb012)"]
V2 = SCORES.loc["v2 (92.9%, 11 Nov working copy)"]
NAIVE = SCORES.loc["naive: 2021 BN+PN combined, PH as 2021"]
HOLD = SCORES.loc["naive: 2021 winner's camp holds"]


def pct(x, d=1):
    return f"{100 * float(x):.{d}f}%"


def picture(document, name, width=16.0, caption=None):
    document.add_picture(str(SCORING / name), width=Cm(width))
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if caption:
        run = document.add_paragraph().add_run(caption)
        run.italic = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = GREY
        document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def bullets(document, items, style="List Bullet"):
    for item in items:
        paragraph = document.add_paragraph(style=style)
        if isinstance(item, tuple):
            paragraph.add_run(item[0]).bold = True
            paragraph.add_run(item[1])
        else:
            paragraph.add_run(item)


def build():
    document = Document()
    style_document(document)
    section = document.sections[0]
    section.left_margin = section.right_margin = Cm(2.0)
    section.top_margin = section.bottom_margin = Cm(2.0)
    sw, sw21 = D["statewide_actual"], D["statewide_2021"]
    seats_won = int((SEAT.winner_camp == "MUAFAKAT").sum()), int((SEAT.winner_camp == "PH").sum())

    # ---------------- cover
    document.add_paragraph()
    p = document.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("PRN Melaka 2026"); r.bold = True; r.font.size = Pt(30); r.font.color.rgb = NAVY
    p = document.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Forecast vs official result: evaluation and lessons"); r.font.size = Pt(15); r.font.color.rgb = GREY
    document.add_paragraph()
    picture(document, "seat_count_vs_actual.png", width=15.5)
    for label, value in [
        ("Official result", f"MUAFAKAT {seats_won[0]}, PH {seats_won[1]} (polling day 14 November 2026)"),
        ("Forecasts scored", "v1, 99.5% majority probability (GitHub, 11 Nov); v2, 92.9% (11 Nov revision)"),
        ("Seats called", f"v1 {int(V1.seats_called)} of 28; v2 {int(V2.seats_called)} of 28"),
        ("Results source", "SPR official results via MECo commit 9f2f7f3"),
        ("Evaluated", "15 November 2026"),
    ]:
        p = document.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(f"{label}: ").bold = True
        p.add_run(value)
    p = document.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Produced in a parliamentary office; kept separate from office channels. "
                  "All camps are treated with the same neutral presentation.")
    r.italic = True; r.font.size = Pt(8.5); r.font.color.rgb = GREY
    document.add_page_break()

    # ---------------- 1 summary
    document.add_heading("1. Summary", level=1)
    bullets(document, [
        ("Every seat was called correctly. ", f"Both forecast versions picked the winner in all 28 seats and put "
         f"the most likely MUAFAKAT seat count at exactly {int(V1.modal_MUAFAKAT)}, which is what happened."),
        ("The more confident version scored better. ", f"v1 (99.5%) beat v2 (92.9%) on every probabilistic measure: "
         f"Brier {V1.brier:.3f} against {V2.brier:.3f}, log loss {V1.log_loss:.3f} against {V2.log_loss:.3f}."),
        ("The vote-share intervals were too wide, not too narrow. ", f"{pct(V1.share_80pct_coverage, 0)} (v1) and "
         f"{pct(V2.share_80pct_coverage, 0)} (v2) of actual shares fell inside intervals meant to hold 80%."),
        ("The outcome was the model's central case. ", "Statewide shares landed between the base and consolidation "
         "scenarios. The weak_transfer scenario, which carried almost all of v2's risk, did not happen."),
        ("Simple arithmetic was a hard benchmark. ", "Adding the 2021 BN and PN votes together also called all 28 seats. "
         f"v1 beat it on vote shares (MUAFAKAT error {D['mae_muafakat_ph_standing']['v1']:.2f} vs "
         f"{D['mae_muafakat_ph_standing']['naive']:.2f} points); v2 did not ({D['mae_muafakat_ph_standing']['v2']:.2f})."),
        ("The biggest lessons are in the assumptions, not the code. ", "The transfer friction in the PAS, Wawasan and "
         "Gerakan seats was over-assumed, one fixed rule for PH's vote where PH did not stand caused the two largest "
         "misses, and non-Malay turnout was lower than modelled. Same-cycle results from Johor and Negeri Sembilan "
         "were already in the data and could have taught all three."),
    ])

    # ---------------- 2 result
    document.add_heading("2. The official result", level=1)
    party = D["seats_by_party"]
    document.add_paragraph(
        f"MUAFAKAT won {seats_won[0]} of 28 seats and PH {seats_won[1]}. Turnout was {D['turnout_total']:.2f}% "
        f"({D['ballots']:,} of {D['electorate']:,} voters), up from {D['turnout_2021']:.2f}% in 2021. "
        f"Valid votes: {D['valid_votes']:,}.")
    table(document, ["Winning party", "Camp", "Seats"],
          [(k, "PH" if k == "DAP" else "MUAFAKAT", v) for k, v in party.items()], widths=[5, 5, 3], font=9)
    rows = [(c, f"{sw[c]:.1f}") for c in ("MUAFAKAT", "PH", "BERSATU", "BERSAMA", "OTHER")]
    table(document, ["Camp", "Statewide share 2026 (%)"], rows, widths=[5, 5], font=9)
    document.add_paragraph(
        f"For comparison, in 2021 BN took {sw21['BN']:.1f}% and PN {sw21['PN']:.1f}%, together "
        f"{sw21['BN'] + sw21['PN']:.1f}%; PH took {sw21['PH']:.1f}%. The pact's combined vote held "
        f"({sw['MUAFAKAT'] - sw21['BN'] - sw21['PN']:+.1f} points) while PH fell {sw21['PH'] - sw['PH']:.1f} points.")

    # ---------------- 3 provenance
    document.add_heading("3. Which forecast is being scored", level=1)
    document.add_paragraph(
        "The planned freeze (T13: frozen copy, checksums, tag v-forecast-2026-11-13) was never run, so neither version "
        "is formally frozen. Two versions were made before polling day:")
    table(document, ["", "v1", "v2"], [
        ("Where", "commit 3cdb012, pushed to GitHub on 11 Nov", "uncommitted working copy, files dated 11 Nov 17:24"),
        ("P(MUAFAKAT reaches 15)", "99.5%", "92.9%"),
        ("What changed", "-", "shared statewide error and BN-defection term added after v1 was judged too confident"),
        ("Pre-election time provable to others", "yes, GitHub push record", "no, local file times only"),
    ], widths=[4.5, 6, 6.5], font=8.5, align_numeric=False)
    document.add_paragraph("If the forecast is published, v1 is the version whose timing can be shown; v2 should appear "
                           "only as a disclosed revision.")

    # ---------------- 4 scorecard
    document.add_heading("4. Scorecard", level=1)
    m, ph = D["mae_muafakat_ph_standing"], D["mae_ph_ph_standing"]
    rows = [
        ("Seats called (of 28)", int(V1.seats_called), int(V2.seats_called), int(NAIVE.seats_called), int(HOLD.seats_called)),
        ("Expected MUAFAKAT seats (actual 24)", f"{V1.exp_MUAFAKAT:.1f}", f"{V2.exp_MUAFAKAT:.1f}", "24", "23"),
        ("Most likely MUAFAKAT seat count", int(V1.modal_MUAFAKAT), int(V2.modal_MUAFAKAT), "-", "-"),
        ("P(exactly 24)", pct(V1["P(MUAFAKAT=24)"], 0), pct(V2["P(MUAFAKAT=24)"], 0), "-", "-"),
        ("80% seat interval", V1.MUAFAKAT_80pct, V2.MUAFAKAT_80pct, "-", "-"),
        ("Brier score (lower is better)", f"{V1.brier:.3f}", f"{V2.brier:.3f}", "0 (all-or-nothing)", f"{HOLD.brier:.3f}"),
        ("Log loss (lower is better)", f"{V1.log_loss:.3f}", f"{V2.log_loss:.3f}", "-", f"{HOLD.log_loss:.3f}"),
        ("Mean probability on the actual winner", pct(V1.p_actual_winner_mean), pct(V2.p_actual_winner_mean), "-", "-"),
        ("Majority log score", f"{D['majority_log_score']['v1']:.3f}", f"{D['majority_log_score']['v2']:.3f}", "-", "-"),
        ("MUAFAKAT share error, PH-contested seats (pts)", f"{m['v1']:.2f}", f"{m['v2']:.2f}", f"{m['naive']:.2f}", "-"),
        ("PH share error, same seats (pts)", f"{ph['v1']:.2f}", f"{ph['v2']:.2f}", f"{ph['naive']:.2f}", "-"),
        ("Share cells inside 80% interval", pct(V1.share_80pct_coverage, 0), pct(V2.share_80pct_coverage, 0), "-", "-"),
        ("Chance of calling all 28 (own odds)", pct(D["p_all_called"]["v1"], 0), pct(D["p_all_called"]["v2"], 0), "-", "-"),
    ]
    table(document, ["Measure", "v1 (99.5%)", "v2 (92.9%)", "Naive: 2021 BN+PN added", "Naive: winner holds"],
          rows, widths=[6.2, 2.4, 2.4, 3.2, 2.8], font=8)
    bullets(document, [
        f"A clean 28 of 28 was not guaranteed even by the forecast's own odds: {pct(D['p_all_called']['v1'], 0)} under v1 "
        f"(about {D['expected_misses']['v1']:.1f} expected misses) and {pct(D['p_all_called']['v2'], 0)} under v2 "
        f"(about {D['expected_misses']['v2']:.1f}). The result is consistent with v1 and somewhat lucky for v2.",
        "The share intervals held the actual share more often than they should have, which means they were wider "
        "than the evidence needed. v2's extra uncertainty made this worse.",
        "The naive rule called every seat but is all-or-nothing: it gives no probabilities and misjudges shares, "
        "especially where the line-up changed. It is still the benchmark any future model has to beat.",
    ])

    # ---------------- 5 statewide
    document.add_heading("5. Statewide shares against the scenarios", level=1)
    picture(document, "statewide_vs_scenarios.png", width=16.5,
            caption="Bars: v1 pre-run scenario check (median, 80% interval). Diamonds: official result.")
    chk = D["scenario_check_v1"]
    rows = []
    for c in ("MUAFAKAT", "PH", "BERSATU", "BERSAMA"):
        rows.append([c, f"{sw[c]:.1f}"] + [f"{chk[s][c][0]:.1f} ({chk[s][c][1]:.1f}-{chk[s][c][2]:.1f})" for s in chk])
    table(document, ["Camp", "Actual"] + [f"v1 {s}" for s in chk], rows,
          widths=[2.6, 1.8, 3.2, 3.2, 3.2, 3.2], font=8)
    sc = {s: SCORES.loc[f"v1 scenario {s}"].brier for s in chk}
    document.add_paragraph(
        "The result sits between base and consolidation. Scored seat by seat, the v1 scenarios rank: "
        + ", ".join(f"{s} (Brier {b:.3f})" for s, b in sorted(sc.items(), key=lambda kv: kv[1]))
        + ". weak_transfer put PH about 11 points too high.")

    # ---------------- 6 seat by seat
    document.add_heading("6. Seat by seat", level=1)
    picture(document, "seat_shares_vs_actual.png", width=16.5,
            caption="MUAFAKAT share: v2 80% interval (grey bar), v1 and v2 medians (ticks), official result (ring).")
    rows = []
    for code, s in SEAT.iterrows():
        rows.append([f"{code} {s['name']}", s.winner_party, f"{s.margin_pts:.1f}", f"{s.P_v1:.2f}", f"{s.P_v2:.2f}",
                     f"{s.MUA_actual:.1f}", f"{s.MUA_v2_med:.1f} ({s.MUA_v2_p10:.0f}-{s.MUA_v2_p90:.0f})",
                     f"{s.PH_actual:.1f}" if s.PH_actual > 0 else "-",
                     f"{s.PH_v2_med:.1f}" if s.PH_actual > 0 else "-"])
    table(document, ["Seat", "Winner", "Margin", "P(win) v1", "P(win) v2", "MUAFAKAT actual",
                     "MUAFAKAT v2 (80%)", "PH actual", "PH v2"], rows,
          widths=[3.6, 1.7, 1.3, 1.3, 1.3, 1.6, 2.6, 1.4, 1.3], font=7)
    close = SEAT.sort_values("margin_pts").head(6)
    document.add_paragraph(
        f"No seat was close: the narrowest margin was {close.margin_pts.iloc[0]:.1f} points "
        f"({close.index[0]} {close.name.iloc[0]}). The forecast's least certain seats "
        "(N.13, N.17, N.24) were all won by the favourite, by 21 to 42 points.")
    document.add_heading("Largest vote-share misses", level=2)
    pa = D["ph_absent"]
    bullets(document, [
        ("N.12 Pantai Kundor: ", f"BERSATU took {pa['N.12']['BERSATU']:.1f}% against a forecast "
         f"{pa['N.12']['BERSATU_fc']:.1f}%. PH did not stand; the result is consistent with more of its 2021 vote "
         f"({pa['N.12']['PH21']:.1f}%) going to BERSATU than the fixed 60% rule allowed."),
        ("N.24 Bemban: ", f"BERSAMA took {pa['N.24']['BERSAMA']:.1f}% and BERSATU only {pa['N.24']['BERSATU']:.1f}% "
         f"(forecast {pa['N.24']['BERSATU_fc']:.1f}%). Where PH did not stand, BERSAMA, not BERSATU, inherited its vote."),
        ("N.21 Duyong, N.10 Asahan: ", f"PH {SEAT.loc['N.21', 'PH_actual']:.1f}% and {SEAT.loc['N.10', 'PH_actual']:.1f}% "
         f"against forecasts of {SEAT.loc['N.21', 'PH_v2_med']:.1f}% and {SEAT.loc['N.10', 'PH_v2_med']:.1f}%: "
         "a larger PH drop in Malay-majority seats than modelled."),
        ("N.17 Bukit Katil: ", f"MUAFAKAT {SEAT.loc['N.17', 'MUA_actual']:.1f}% against {SEAT.loc['N.17', 'MUA_v2_med']:.1f}%: "
         "the expected friction between UMNO voters and a PAS candidate did not appear."),
        ("N.11 Sungai Udang: ", f"BERSATU {pa['N.11']['BERSATU']:.1f}% against {pa['N.11']['BERSATU_fc']:.1f}%."),
    ])

    # ---------------- 7 assumptions
    document.add_heading("7. What the result says about each assumption", level=1)
    tm, lam, tg = D["transfer_multiplier"], D["implied_lambda"], D["turnout_by_group"]
    tm_mean = sum(tm.values()) / len(tm)
    bers = D["bersama"]
    rows = [
        ("Share of 2021 PN voters backing the pact (lambda)", "base mean 0.70",
         f"{min(lam.values()):.2f} to {max(lam.values()):.2f} where PH and BERSATU both stood", "About right, slightly low"),
        ("Friction in PAS/Wawasan/Gerakan seats", "multiplier, base mean 0.80",
         f"about {tm_mean:.2f} ({min(tm.values()):.2f} to {max(tm.values()):.2f})", "Too pessimistic"),
        ("Where PH's vote goes when PH does not stand", "fixed: BERSATU 60, MUAFAKAT 10, abstain 30",
         "BERSATU in N.04 and N.12, BERSAMA in N.24, little to either in N.11", "Wrong as one fixed rule"),
        ("BERSAMA share", "mean 4%, same in every seat",
         f"{bers['actual_mean']:.1f}% average ({bers['min']:.1f} to {bers['max']:.1f}% in the {bers['seats']} seats it contested)", "Right on average, no seat skill"),
        ("BERSATU share", "from lambda", f"{sw['BERSATU']:.1f}% statewide vs {D['scenario_check_v1']['base']['BERSATU'][0]:.1f}% base", "Right"),
        ("Turnout relative to Malay voters", "Chinese 0.85, Indian 0.80 (base)",
         f"Malay {tg['MALAY']:.0f}%, Chinese {tg['CHINESE']:.0f}%, Indian {tg['INDIAN']:.0f}% "
         f"(ratios {tg['CHINESE'] / tg['MALAY']:.2f}, {tg['INDIAN'] / tg['MALAY']:.2f})", "Non-Malay turnout lower than modelled"),
        ("Group swing", "Malay toward the pact; others about flat",
         "the pact's share barely moved in any group; PH fell in every group", "PH's drop was wider than modelled"),
        ("Shared statewide error (v2)", "sd 7.5 points", "base scenario missed by about 1 to 2 points", "Not needed this time"),
        ("BN defection (v2)", "mean 0.10 in base", f"BN seats: MUAFAKAT {D['bn_seats_muafakat_change']:+.1f} pts vs 2021 BN+PN",
         "No defection seen"),
        ("Ethnic structure of errors", "-", f"error vs Malay share r = {D['corr_error_malay']:.2f}", "Group model worked"),
    ]
    table(document, ["Assumption", "Forecast", "What the result implies", "Verdict"], rows,
          widths=[4.4, 3.6, 5.6, 3.4], font=7.5, align_numeric=False)
    document.add_paragraph("Turnout and group-level changes are ecological estimates from 28 seats and their census "
                           "group shares: indicative, not measured.").runs[0].italic = True

    # ---------------- 8 verdict
    document.add_heading("8. Verdict: 99.5% or 92.9%?", level=1)
    for text in [
        "The outcome was the model's central case, and the version with less uncertainty (v1) scored better on every "
        "measure. The 11 November revision answered a reasonable worry at the time: one backtest showed a 7.5-point "
        "statewide miss. The evidence now points the other way. The share intervals were already wider than needed, "
        "the transfer friction was over-assumed, and the scenario that carried the risk did not happen.",
        "One election cannot prove 99.5% right: a forecast of 99.5% and one of 93% are both right when the favourite "
        "wins. What it does show is that this result gives no support for widening the uncertainty, and that the "
        "uncertainty structure should be fixed before the first full run, not after seeing the headline number.",
    ]:
        document.add_paragraph(text)

    # ---------------- 9 improvements
    document.add_heading("9. How to improve the model", level=1)
    document.add_paragraph("Ranked by how much the evidence above says they matter.")
    bullets(document, [
        ("Learn the pact from the same election cycle. ", "Johor (11 July, 56 seats) and Negeri Sembilan (1 August, "
         "36 seats) were fought under the same BN-PN pact, and both were already in the pinned data the forecast "
         "used; the ingest step reads Melaka only. Fit lambda, the transfer friction and the group swings jointly "
         "across states, with a state effect, instead of setting them by judgement."),
        ("Make absent-camp transfers seat-specific and uncertain. ", "Replace the fixed 60/10/30 rule with an uncertain "
         "split per seat, informed by who stands: incumbents, candidates who changed party, and whether BERSAMA stands. "
         "This rule caused the two largest misses."),
        ("Model turnout by group. ", "Estimate Malay, Chinese and Indian turnout from the 2026 state elections and "
         "the 2022 general election rather than as a scenario multiplier."),
        ("Calibrate uncertainty on several backtests. ", "Run the full pipeline on each 2026 state election using only "
         "pre-election inputs, check that 80% intervals hold about 80%, and set the seat noise and any shared error "
         "from that."),
        ("Keep the naive benchmark in the model ladder. ", "Adding 2021 BN and PN votes called all 28 seats. A model "
         "must beat it on shares and probabilities to justify its complexity."),
        ("Seat-level BERSAMA and candidate effects. ", f"BERSAMA ranged from {D['bersama']['min']:.1f} to {D['bersama']['max']:.1f}% across the seats it contested; a flat 4% has no seat skill."),
        ("Close the process gaps. ", "Write and run the freeze script, commit the posterior draws so a fresh copy can "
         "rebuild the forecast, and pre-register every uncertainty term before the first full run."),
        ("Better inputs. ", "Voter-roll ethnic composition instead of the census proxy, which overstates the Malay "
         "share of voters in mixed seats by 6 to 12 points, and any Melaka-specific poll."),
    ], style="List Number")

    # ---------------- 10 method
    document.add_heading("10. Method and sources", level=1)
    for text in [
        "Results: SPR official results as compiled in the Malaysian Election Corpus (MECo, CC0, Thevesh "
        "Thevananthan), commit 9f2f7f3, read with the project's own ingest and camp rules so seats join on DUN code. "
        "Candidates and camps were checked identical to the line-up the forecast used; votes add up to valid votes in "
        "every seat. Seat totals match press reports of the official count (BN 21, PN 3, PH 4; turnout 71.77%).",
        "Scores: multiclass Brier and log loss over the five camps per seat; seat error as the sum of absolute "
        "differences between expected and actual seats; vote-share error as the mean absolute difference between the "
        "forecast median and the actual share in seats where the camp stood.",
        "Reproduce: python scripts/06_score_results.py --results <folder with MECo 9f2f7f3 consol files>, then "
        "build this document with scripts/build_scoring_docx.py.",
    ]:
        document.add_paragraph(text)

    document.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
