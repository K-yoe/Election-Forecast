"""Post-election scoring (15 Nov 2026): the pre-election forecasts against the official
PRN Melaka 2026 (SE-16) results.

Get the results without moving the pinned MECo clone (the forecast stays reproducible):
  git -C data/raw/meco fetch
  git -C data/raw/meco show 9f2f7f3:data/consol_ballots.csv > <dir>/consol_ballots.csv
  git -C data/raw/meco show 9f2f7f3:data/consol_stats.csv   > <dir>/consol_stats.csv
  python scripts/06_score_results.py --results <dir>

Read-only for the forecast outputs. v1 = commit 3cdb012 (pushed 2026-11-11, 99.5%);
v2 = the 2026-11-11 working-tree revision (92.9%), read from outputs/forecast/.
"""
import argparse, io, json, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--results", required=True, help="folder with MECo 9f2f7f3 consol_ballots.csv and consol_stats.csv")
_ap.add_argument("--out", default=str(REPO / "outputs" / "scoring"))
_args = _ap.parse_args()
OUT = Path(_args.out); OUT.mkdir(parents=True, exist_ok=True)

from melaka import ingest, lineup, remap, demographics, evaluate
from melaka.lineup import CAMPS
camps = list(CAMPS)

# ---------------- forecast inputs (pinned MECo, as the forecast saw them)
ballots_pre, stats_pre = ingest.load_ballots(), ingest.load_stats()
W = demographics.electorate_shares(demographics.load_demographics())
seats = list(W.index)
y21 = remap.bloc_shares(ballots_pre, stats_pre, "SE-15").reindex(seats)
lu_pre = lineup.build_lineup(ballots_pre)

# ---------------- results (MECo 9f2f7f3)
ingest.MECO = Path(_args.results)
ballots, stats = ingest.load_ballots(), ingest.load_stats()
lu = lineup.build_lineup(ballots)
assert len(lu) == len(lu_pre) and (lu.candidate_uid.values == lu_pre.candidate_uid.values).all(), "lineup changed"
r16 = ballots[ballots.election == "SE-16"].set_index("candidate_uid")
lu["votes"] = lu.candidate_uid.map(r16.votes).astype(int)
lu["result"] = lu.candidate_uid.map(r16.result)
st16 = stats[stats.election == "SE-16"].set_index("dun_code").reindex(seats)
votes = lu.pivot_table(index="dun_code", columns="camp", values="votes", aggfunc="sum", fill_value=0)
votes = votes.reindex(index=seats, columns=camps, fill_value=0)
assert (votes.sum(1).values == st16.votes_valid.values).all(), "votes do not add up to votes_valid"
actual = votes.div(votes.sum(1), axis=0)
win_camp = actual.idxmax(1)
win_idx = np.array([camps.index(c) for c in win_camp])
winner_rows = lu[lu.result.isin(["won", "won_uncontested"])].set_index("dun_code").reindex(seats)
presence = lineup.presence_matrix(lu).reindex(seats)
boost = set(lu_pre[(lu_pre.camp == "MUAFAKAT") & lu_pre.party.isin(("PAS", "WAWASAN", "GERAKAN"))].dun_code)

print("== Official result (MECo SE-16) ==")
print("seats by camp:", win_camp.value_counts().to_dict())
print("seats by winning party:", winner_rows.party.value_counts().to_dict())
print(f"turnout {100*st16.ballots_issued.sum()/st16.voters_total.sum():.2f}%  "
      f"(MECo stats), valid votes {st16.votes_valid.sum():,}")
sw = votes.sum() / votes.sum().sum()
print("statewide camp shares %:", (100 * sw).round(2).to_dict())
v21 = remap.bloc_votes(ballots_pre, "SE-15"); s21 = v21.sum() / v21.sum().sum()
print("2021 statewide %:", (100 * s21).round(2).to_dict(), " BN+PN =", round(100*(s21.BN+s21.PN), 2))

# ---------------- load forecasts
def git_csv(rev, path, **kw):
    raw = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:{path}"], capture_output=True, check=True).stdout
    return raw

def load_forecast(rev):
    f = {}
    for name in ("mixture_P_win", "mixture_share_median", "mixture_share_p10", "mixture_share_p90"):
        p = f"outputs/forecast/{name}.csv"
        src = io.BytesIO(git_csv(rev, p)) if rev else REPO / p
        f[name] = pd.read_csv(src, index_col=0).reindex(index=seats, columns=camps)
    p = "outputs/forecast/seat_counts.parquet"
    f["counts"] = pd.read_parquet(io.BytesIO(git_csv(rev, p)) if rev else REPO / p)
    p = "outputs/forecast/majority.json"
    f["majority"] = json.loads(git_csv(rev, p) if rev else (REPO / p).read_text())
    for sc in ("base", "consolidation", "weak_transfer", "abstention"):
        p = f"outputs/forecast/scenario_{sc}_P_win.csv"
        src = io.BytesIO(git_csv(rev, p)) if rev else REPO / p
        f[f"P_{sc}"] = pd.read_csv(src, index_col=0).reindex(index=seats, columns=camps)
        p = f"outputs/forecast/scenario_{sc}_shares.csv"
        src = io.BytesIO(git_csv(rev, p)) if rev else REPO / p
        f[f"S_{sc}"] = pd.read_csv(src, index_col=0).reindex(index=seats, columns=camps)
    return f

F = {"v1 (99.5%, commit 3cdb012)": load_forecast("3cdb012"), "v2 (92.9%, 11 Nov working copy)": load_forecast(None)}

# naive benchmarks, deterministic
naive = remap.remap_to_2026(y21, 1.0).reindex(seats)[camps]          # lambda = 1: pact keeps all BN+PN
naive = naive.where(presence, 0.0); naive = naive.div(naive.sum(1), axis=0)
prev = pd.DataFrame(0.0, index=seats, columns=camps)                  # previous winner's camp holds
prev_bloc = y21.idxmax(1).map({"BN": "MUAFAKAT", "PN": "MUAFAKAT", "PH": "PH", "OTHER": "OTHER"})
for s, c in prev_bloc.items(): prev.loc[s, c] = 1.0

def summarise(name, P, med=None, p10=None, p90=None, counts=None):
    P_ = P.to_numpy(); K = len(camps)
    exp, act, err = evaluate.seat_error(P_, win_idx, K)
    row = {"model": name,
           "brier": evaluate.brier_multiclass(P_, win_idx),
           "log_loss": evaluate.log_loss(P_, win_idx),
           "seats_called": int((P_.argmax(1) == win_idx).sum()),
           "p_actual_winner_mean": float(P_[np.arange(28), win_idx].mean()),
           "exp_MUAFAKAT": exp[0], "exp_PH": exp[1], "exp_BERSATU": exp[2],
           "seat_error_L1": float(err.sum())}
    if med is not None:
        stand = presence.to_numpy()
        e = (med - actual).to_numpy()[stand]
        row["share_mae_standing_pts"] = 100 * float(np.abs(e).mean())
        row["muafakat_bias_pts"] = 100 * float((med - actual)["MUAFAKAT"].mean())
        inside = ((actual >= p10) & (actual <= p90)).to_numpy()[stand]
        row["share_80pct_coverage"] = float(inside.mean())
    if counts is not None:
        mu = counts["MUAFAKAT"].to_numpy(); a = int(act[0])
        row["P(MUAFAKAT=24)"] = float((mu == a).mean())
        row["P(MUAFAKAT>=24)"] = float((mu >= a).mean())
        row["MUAFAKAT_80pct"] = f"{np.percentile(mu,10):.0f}-{np.percentile(mu,90):.0f}"
        row["actual_in_80pct"] = bool(np.percentile(mu, 10) <= a <= np.percentile(mu, 90))
        row["modal_MUAFAKAT"] = int(pd.Series(mu).mode()[0])
    return row

rows = [summarise(n, f["mixture_P_win"], f["mixture_share_median"], f["mixture_share_p10"],
                  f["mixture_share_p90"], f["counts"]) for n, f in F.items()]
for n, f in F.items():
    for sc in ("base", "consolidation", "weak_transfer", "abstention"):
        rows.append(summarise(f"{n.split()[0]} scenario {sc}", f[f"P_{sc}"], f[f"S_{sc}"]))
rows.append(summarise("naive: 2021 BN+PN combined, PH as 2021", naive.eq(naive.max(1), axis=0).astype(float), naive))
rows.append(summarise("naive: 2021 winner's camp holds", prev))
score = pd.DataFrame(rows).set_index("model")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\n== Scores (lower Brier/log loss is better) ==")
print(score.round(3).to_string())
score.to_csv(OUT / "scores.csv")

# ---------------- seat by seat
v1, v2 = (F[k] for k in F)
seat = pd.DataFrame({
    "name": ballots[ballots.election == "SE-16"].drop_duplicates("dun_code").set_index("dun_code").dun_name.reindex(seats),
    "winner_camp": win_camp, "winner_party": winner_rows.party,
    "transfer_seat": [s in boost for s in seats],
    "malay_pct": (100 * W["MALAY"]).round(1),
    "P_v1": [v1["mixture_P_win"].loc[s, c] for s, c in win_camp.items()],
    "P_v2": [v2["mixture_P_win"].loc[s, c] for s, c in win_camp.items()],
    "MUA_actual": 100 * actual.MUAFAKAT, "MUA_v2_med": 100 * v2["mixture_share_median"].MUAFAKAT,
    "MUA_v2_p10": 100 * v2["mixture_share_p10"].MUAFAKAT, "MUA_v2_p90": 100 * v2["mixture_share_p90"].MUAFAKAT,
    "PH_actual": 100 * actual.PH, "PH_v2_med": 100 * v2["mixture_share_median"].PH,
    "BERSATU_actual": 100 * actual.BERSATU, "BERSATU_v2_med": 100 * v2["mixture_share_median"].BERSATU,
    "BERSAMA_actual": 100 * actual.BERSAMA, "BERSAMA_v2_med": 100 * v2["mixture_share_median"].BERSAMA,
    "OTHER_actual": 100 * actual.OTHER,
    "naive_MUA": 100 * naive.MUAFAKAT,
    "BNPN21": 100 * (y21.BN + y21.PN), "PH21": 100 * y21.PH,
    "turnout_26": 100 * st16.ballots_issued / st16.voters_total,
    "margin_pts": 100 * (actual.apply(lambda r: r.nlargest(2).iloc[0] - r.nlargest(2).iloc[1], axis=1)),
})
seat["MUA_err_v2"] = seat.MUA_v2_med - seat.MUA_actual
seat["MUA_in_80"] = (seat.MUA_actual >= seat.MUA_v2_p10) & (seat.MUA_actual <= seat.MUA_v2_p90)
seat["MUA_change_vs_BNPN21"] = seat.MUA_actual - seat.BNPN21
seat["PH_change_vs_21"] = seat.PH_actual - seat.PH21
seat.to_csv(OUT / "seat_by_seat.csv", float_format="%.2f")
print("\n== Seat by seat ==")
print(seat.drop(columns=["MUA_v2_p10", "MUA_v2_p90"]).round(1).to_string())

# ---------------- diagnostics
print("\n== Diagnostics ==")
print("MUAFAKAT share error v2 (median - actual), pts: mean %.2f, MAE %.2f" %
      (seat.MUA_err_v2.mean(), seat.MUA_err_v2.abs().mean()))
for col in ("malay_pct",):
    print(f"corr(MUA error, {col}) = {np.corrcoef(seat.MUA_err_v2, seat[col])[0,1]:.3f}")
print("corr(MUA change vs BN+PN 2021, malay_pct) =",
      round(np.corrcoef(seat.MUA_change_vs_BNPN21, seat.malay_pct)[0, 1], 3))
print("corr(PH change vs 2021, malay_pct) =", round(np.corrcoef(seat.PH_change_vs_21, seat.malay_pct)[0, 1], 3))
print("mean MUA change vs BN+PN 2021: transfer seats %.2f, BN seats %.2f" %
      (seat[seat.transfer_seat].MUA_change_vs_BNPN21.mean(), seat[~seat.transfer_seat].MUA_change_vs_BNPN21.mean()))
print(f"MUAFAKAT 80pct share interval coverage v2: {int(seat.MUA_in_80.sum())}/28")
# simple OLS of seat change on group mix: implied group-level change
X = np.column_stack([W["MALAY"], W["CHINESE"], W["INDIAN"]])
for target in ("MUA_change_vs_BNPN21", "PH_change_vs_21"):
    coef, *_ = np.linalg.lstsq(X, seat[target].to_numpy(), rcond=None)
    print(f"group-mix regression of {target}: MALAY {coef[0]:.1f}, CHINESE {coef[1]:.1f}, INDIAN {coef[2]:.1f} pts")
# statewide forecast vs actual, from the scenario check (2026-electorate weighted, pre-run)
for n, rev in (("v1", "3cdb012"), ("v2", None)):
    p = "outputs/forecast/scenario_check.csv"
    chk = pd.read_csv(io.BytesIO(git_csv(rev, p)) if rev else REPO / p, index_col=0)
    print(f"\n{n} scenario check, statewide median (p10-p90) vs actual:")
    for c in ("MUAFAKAT", "PH", "BERSATU", "BERSAMA"):
        print(f"  {c:9s} actual {100*sw[c]:5.1f} | " + " | ".join(
            f"{sc} {chk.loc[sc, c+'_med']:.1f} ({chk.loc[sc, c+'_p10']:.1f}-{chk.loc[sc, c+'_p90']:.1f})"
            for sc in chk.index))
json.dump({"statewide_actual": sw.to_dict(), "seats": win_camp.value_counts().to_dict()},
          open(OUT / "actual.json", "w"), indent=1)

# ---------------- charts (neutral colours: one per camp, same as the forecast report)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
GREY, INK, MID = "#9aa0a6", "#202124", "#5f6368"

order = seat.sort_values("MUA_actual").index
fig, ax = plt.subplots(figsize=(10, 7.2))
y = np.arange(len(order))
ax.hlines(y, seat.loc[order, "MUA_v2_p10"], seat.loc[order, "MUA_v2_p90"], color=GREY, lw=5, alpha=0.55,
          label="v2 80% interval")
ax.scatter(100 * v1["mixture_share_median"].MUAFAKAT.loc[order], y, marker="|", s=160, color=MID, label="v1 median")
ax.scatter(seat.loc[order, "MUA_v2_med"], y, marker="|", s=160, color=INK, label="v2 median")
ax.scatter(seat.loc[order, "MUA_actual"], y, marker="o", s=36, facecolors="white", edgecolors=INK, linewidths=1.4, zorder=3, label="actual")
ax.axvline(50, color=GREY, ls=":", lw=1)
ax.set_yticks(y, [f"{s} {seat.loc[s, 'name']}{' *' if seat.loc[s, 'transfer_seat'] else ''}" for s in order], fontsize=7.5)
ax.set_xlabel("MUAFAKAT vote share, %")
ax.set_title("MUAFAKAT share by seat: forecast vs official result (* = PAS/Wawasan/Gerakan candidate)", fontsize=9.5)
ax.legend(fontsize=8, loc="lower right", frameon=False)
fig.tight_layout(); fig.savefig(OUT / "seat_shares_vs_actual.png", dpi=140); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.8))
bins = np.arange(-0.5, 29.5, 1)
for (name, f), colour in zip(F.items(), (MID, INK)):
    ax.hist(f["counts"]["MUAFAKAT"], bins=bins, density=True, histtype="step", lw=1.8, color=colour,
            label=f"{name.split()[0]}: P(>=15) {100 * f['majority']['P_MUAFAKAT>=15']:.1f}%")
ax.axvline(int((win_camp == "MUAFAKAT").sum()), color=INK, lw=2, ls="--", label="actual: 24")
ax.axvline(14.5, color=GREY, ls=":", lw=1)
ax.set_xlabel("MUAFAKAT seats"); ax.set_ylabel("share of draws")
ax.set_title("Forecast seat distribution vs result", fontsize=9.5)
ax.legend(fontsize=8, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "seat_count_vs_actual.png", dpi=140); plt.close(fig)
print("charts written to", OUT)

# ---------------- diagnostics bundle for the Word report (every number it quotes)
diag = {}
m = seat.PH_actual > 0
v1_med = 100 * v1["mixture_share_median"]
diag["mae_muafakat_ph_standing"] = {
    "v1": float((v1_med.MUAFAKAT - seat.MUA_actual)[m].abs().mean()),
    "v2": float((seat.MUA_v2_med - seat.MUA_actual)[m].abs().mean()),
    "naive": float((seat.naive_MUA - seat.MUA_actual)[m].abs().mean())}
diag["mae_ph_ph_standing"] = {
    "v1": float((v1_med.PH - seat.PH_actual)[m].abs().mean()),
    "v2": float((seat.PH_v2_med - seat.PH_actual)[m].abs().mean()),
    "naive": float((seat.PH21 - seat.PH_actual)[m].abs().mean())}
diag["p_all_called"] = {k: float(np.prod(seat[f"P_{k}"].clip(upper=1))) for k in ("v1", "v2")}
diag["expected_misses"] = {k: float((1 - seat[f"P_{k}"]).sum()) for k in ("v1", "v2")}
diag["majority_log_score"] = {k.split()[0]: float(-np.log(f["majority"]["P_MUAFAKAT>=15"])) for k, f in F.items()}
t = seat[seat.transfer_seat]
diag["transfer_multiplier"] = {s: float(t.loc[s, "MUA_actual"] / t.loc[s, "BNPN21"]) for s in t.index}
both = seat.index[(seat.PH_actual > 0) & (seat.BERSATU_actual > 0)]
diag["implied_lambda"] = {s: float(1 - seat.loc[s, "BERSATU_actual"] / (100 * y21.loc[s, "PN"])) for s in both}
absent = seat.index[seat.PH_actual == 0]
diag["ph_absent"] = {s: {"PH21": float(100 * y21.loc[s, "PH"]), "PN21": float(100 * y21.loc[s, "PN"]),
                         "BERSATU": float(seat.loc[s, "BERSATU_actual"]), "BERSATU_fc": float(seat.loc[s, "BERSATU_v2_med"]),
                         "BERSAMA": float(seat.loc[s, "BERSAMA_actual"])} for s in absent}
Xg = np.column_stack([W["MALAY"], W["CHINESE"], W["INDIAN"]])
tc, *_ = np.linalg.lstsq(Xg, seat.turnout_26.to_numpy(), rcond=None)
diag["turnout_by_group"] = dict(zip(["MALAY", "CHINESE", "INDIAN"], map(float, tc)))
for target, key in (("MUA_change_vs_BNPN21", "muafakat_change_by_group"), ("PH_change_vs_21", "ph_change_by_group")):
    c, *_ = np.linalg.lstsq(Xg, seat[target].to_numpy(), rcond=None)
    diag[key] = dict(zip(["MALAY", "CHINESE", "INDIAN"], map(float, c)))
diag["corr_error_malay"] = float(np.corrcoef(seat.MUA_err_v2, seat.malay_pct)[0, 1])
diag["bn_seats_muafakat_change"] = float(seat[~seat.transfer_seat].MUA_change_vs_BNPN21.mean())
bs = seat.BERSAMA_v2_med > 0
diag["bersama"] = {"seats": int(bs.sum()), "actual_mean": float(seat.loc[bs, "BERSAMA_actual"].mean()),
                   "forecast_mean": float(seat.loc[bs, "BERSAMA_v2_med"].mean()),
                   "min": float(seat.loc[bs, "BERSAMA_actual"].min()), "max": float(seat.loc[bs, "BERSAMA_actual"].max())}
diag["turnout_total"] = float(100 * st16.ballots_issued.sum() / st16.voters_total.sum())
diag["turnout_2021"] = float(100 * stats_pre[stats_pre.election == "SE-15"].ballots_issued.sum()
                             / stats_pre[stats_pre.election == "SE-15"].voters_total.sum())
diag["statewide_actual"] = {c: float(100 * sw[c]) for c in camps}
diag["statewide_2021"] = {c: float(100 * s21[c]) for c in s21.index}
diag["seats_by_party"] = {k: int(v) for k, v in winner_rows.party.value_counts().items()}
diag["valid_votes"] = int(st16.votes_valid.sum())
diag["electorate"] = int(st16.voters_total.sum()); diag["ballots"] = int(st16.ballots_issued.sum())
chk_v1 = pd.read_csv(io.BytesIO(git_csv("3cdb012", "outputs/forecast/scenario_check.csv")), index_col=0)
diag["scenario_check_v1"] = {sc: {c: [float(chk_v1.loc[sc, f"{c}_{q}"]) for q in ("med", "p10", "p90")]
                                  for c in ("MUAFAKAT", "PH", "BERSATU", "BERSAMA")} for sc in chk_v1.index}
(OUT / "diagnostics.json").write_text(json.dumps(diag, indent=1), encoding="utf-8")

fig, ax = plt.subplots(figsize=(9, 3.9))
scs = list(chk_v1.index); cs = ["MUAFAKAT", "PH", "BERSATU", "BERSAMA"]
width = 0.17; xs = np.arange(len(cs))
shades = ["#c8ccd1", "#a3a8ae", "#7d838a", "#585e65"]
for k, sc in enumerate(scs):
    med = [chk_v1.loc[sc, f"{c}_med"] for c in cs]
    lo = [chk_v1.loc[sc, f"{c}_med"] - chk_v1.loc[sc, f"{c}_p10"] for c in cs]
    hi = [chk_v1.loc[sc, f"{c}_p90"] - chk_v1.loc[sc, f"{c}_med"] for c in cs]
    ax.bar(xs + (k - 1.5) * width, med, width, yerr=[lo, hi], color=shades[k], ecolor=INK,
           error_kw={"lw": 0.8, "capsize": 2}, label=f"v1 {sc}")
ax.scatter(xs, [100 * sw[c] for c in cs], marker="D", s=46, facecolors="white", edgecolors=INK,
           linewidths=1.5, zorder=4, label="actual")
ax.set_xticks(xs, cs); ax.set_ylabel("statewide share, %")
ax.set_title("Statewide shares: pre-run scenario check (median, 80% interval) vs result", fontsize=9.5)
ax.legend(fontsize=7.5, frameon=False, ncol=5, loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "statewide_vs_scenarios.png", dpi=140); plt.close(fig)
print("diagnostics.json and statewide chart written")
