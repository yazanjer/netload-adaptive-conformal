"""Figures from run outputs. python scripts/make_figures.py <results_dir> <fig_dir>"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402


def fmt_dates(ax, months=(1, 7)):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=list(months)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))


R, FIG = sys.argv[1], sys.argv[2]
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
                     "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
C = {"SCP": "#9e9e9e", "CQR": "#4d4d4d", "Roll-CQR": "#8c6d31", "W-CQR": "#bd9e39", "ACI": "#6b6ecf",
     "AgACI": "#393b79", "ACI-HoD": "#d6616b", "AgACI-HoD": "#843c39"}
LS = {"SCP": ":", "CQR": "--", "Roll-CQR": "-.", "W-CQR": "-.", "ACI": "-", "AgACI": "-", "ACI-HoD": "-", "AgACI-HoD": "-"}
MAIN = list(C)
SC = {"S0_static": "S0 static", "S1_moderate": "S1 moderate", "S2_rapid": "S2 rapid", "S3_step": "S3 step"}
cfg = json.load(open("configs/main.json"))
dates = pd.to_datetime(np.load(f"{R}/data_samples.npz")["dates"])
i_te = int(np.where(dates == pd.Timestamp(cfg["split"]["test_start"]))[0][0])
i_ca = int(np.where(dates == pd.Timestamp(cfg["split"]["calib_start"]))[0][0])
tdates = dates[i_te:]


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight")
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------- Fig 1: architecture ----------------
def fig_arch():
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec="#333333", lw=0.6))
        ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=7.2, weight="bold")
        ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=6.4, linespacing=1.3)

    def arr(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.7, color="#333333"))
    box(0.5, 29, 22, 22, "(1) Data", "Ausgrid Solar Home data\n300 homes, Jul 2010-Jun 2013\nGC+CL load and gross PV\n(half-hourly kWh)\nOpen-Meteo weather (Sydney)", "#eeeeee")
    box(26, 29, 22, 22, "(2) Preprocessing", "parse 3 yearly files\n48 slots per day\nweather time shift\n(fitted on training year)\ncalendar and NSW holidays", "#eeeeee")
    box(51.5, 29, 22, 22, "(3) Hidden BTM PV growth", "random adoption order (seed)\nadoption fraction f(d):\nS0 static, S1 0.3 to 0.6,\nS2 0.3 to 1.0, S3 step\nnet load y = load - active PV", "#e7e1d1")
    box(77, 29, 22.5, 22, "(4) Base forecasters", "day-ahead, 48 slots\nquantiles 0.05, 0.5, 0.95\nLGBM-Q, QRF, LSTM-Q\n(pinball loss, Eq. 3)\ntrained on Jul 2010-Jun 2011", "#dde3ee")
    box(0.5, 1, 26, 22, "(5) Conformity scores", "calibration Jul-Sep 2011\nthen every elapsed test day\nabsolute residual (Eq. 4)\nCQR score (Eq. 5)\nwindows: static / sliding /\nexponentially weighted", "#dde3ee")
    box(30, 1, 33, 22, "(6) Online interval layer (daily batch)", "SCP, CQR (static calibration)\nRoll-CQR (window), W-CQR (weights)\nACI: alpha_t update (Eq. 8)\nAgACI: BOA over 8 step sizes (Eqs. 9-10)\nACI-HoD, AgACI-HoD: one process\nper half-hour slot", "#f2dede")
    box(66.5, 1, 33, 22, "(7) Evaluation, Oct 2011-Jun 2013", "coverage: overall, rolling 30-day,\nby slot, midday, sunny/cloudy,\nby penetration level; width;\nWinkler score (Eq. 11)\n4 scenarios x 5 seeds x 3 forecasters\nWilcoxon signed-rank, Holm", "#f2dede")
    arr(22.9, 40, 26, 40)
    arr(48.4, 40, 51.5, 40)
    arr(73.9, 40, 77, 40)
    arr(88, 29, 18, 23.4)
    arr(26.9, 12, 30, 12)
    arr(63.4, 12, 66.5, 12)
    save(fig, "fig01_architecture")


# ---------------- Fig 2: real data samples ----------------
def fig_data():
    z = np.load(f"{R}/data_samples.npz")
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.4))
    ax = axs[0, 0]
    d0 = int(np.where(dates == pd.Timestamp("2011-01-10"))[0][0])
    t = pd.date_range(dates[d0], periods=7 * 48, freq="30min")
    for k, col in zip(range(3), ["#393b79", "#8c6d31", "#843c39"]):
        ax.plot(t, 2 * z["ex_cons"][k, d0:d0 + 7].ravel(), color=col, lw=0.7, label=f"customer {k + 1} load")
        ax.plot(t, -2 * z["ex_pv"][k, d0:d0 + 7].ravel(), color=col, lw=0.7, ls="--")
    ax.set_ylabel("kW (PV shown negative)")
    ax.set_title("(a) Three homes, 10-16 Jan 2011 (solid: GC+CL, dashed: PV)")
    ax.legend(frameon=False, ncol=1, loc="upper left")
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax = axs[0, 1]
    hrs = np.arange(48) / 2 + 0.5
    m = dates.month
    for mm, name, col in ((1, "January", "#843c39"), (7, "July", "#393b79")):
        sel = (m == mm)
        ax.plot(hrs, 2 * z["agg_cons"][sel].mean(0), color=col, label=f"load, {name}")
        ax.plot(hrs, 2 * z["agg_pv"][sel].mean(0), color=col, ls="--", label=f"gross PV (all 300), {name}")
    ax.set_xlabel("hour of day")
    ax.set_ylabel("aggregate kW")
    ax.set_title("(b) Mean daily profiles of the 300-home aggregate")
    ax.set_ylim(0, 680)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax = axs[1, 0]
    ax.hist(z["capacity"], bins=20, color="#7f7f7f", ec="white")
    ax.set_xlabel("PV capacity (kWp)")
    ax.set_ylabel("customers")
    ax.set_title("(c) Rooftop PV capacity of the 300 homes")
    ax = axs[1, 1]
    daily_pv = 2 * z["agg_pv"].mean(1)
    ax.plot(dates, pd.Series(daily_pv).rolling(7, center=True).mean(), color="#bd9e39", label="aggregate PV (7-day mean)")
    ax.plot(dates, pd.Series(2 * z["agg_cons"].mean(1)).rolling(7, center=True).mean(), color="#393b79", label="aggregate load (7-day mean)")
    for x, lab, ha in ((i_ca, "calib. ", "right"), (i_te, " test", "left")):
        ax.axvline(dates[x], color="k", lw=0.5, ls=":")
        ax.text(dates[x], 530, lab, fontsize=6.5, va="top", ha=ha)
    ax.set_ylabel("kW")
    ax.set_title("(d) Daily means over the three years")
    fmt_dates(ax)
    ax.set_ylim(0, 540)
    ax.legend(frameon=False, loc="upper right", ncol=1)
    fig.tight_layout()
    save(fig, "fig02_data_samples")


# ---------------- Fig 3: scenarios ----------------
def fig_scen():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
    cols = {"S0_static": "#7f7f7f", "S1_moderate": "#bd9e39", "S2_rapid": "#843c39", "S3_step": "#393b79"}
    for s in SC:
        z = np.load(f"{R}/scenarios/{s}_s0_series.npz")
        axs[0].plot(dates, z["n_active"] / 300, color=cols[s], label=SC[s])
        mid = pd.Series(z["y"][:, 20:30].mean(1)).rolling(30, center=True).mean()
        axs[1].plot(dates, mid, color=cols[s], label=SC[s])
    for ax in axs:
        ax.axvline(dates[i_te], color="k", lw=0.5, ls=":")
        ax.axvspan(dates[i_ca], dates[i_te], color="#dddddd", alpha=0.6, lw=0)
    axs[0].set_ylabel("PV adoption fraction f(d)")
    axs[0].set_title("(a) Behind-the-meter PV penetration (seed 0)")
    axs[0].legend(frameon=False)
    axs[1].set_ylabel("midday net load, kW (30-day mean)")
    axs[1].set_title("(b) Net load 10:00-15:00 seen by the forecaster")
    axs[1].text(dates[i_ca], axs[1].get_ylim()[0], " calibration", fontsize=6.5, va="bottom")
    for ax in axs:
        fmt_dates(ax)
    fig.tight_layout()
    save(fig, "fig03_scenarios")


# ---------------- Fig 4: rolling coverage + alpha_t ----------------
def fig_roll(scen="S2_rapid", fc="lgbm"):
    fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.0), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    seeds = range(5)
    for mth in MAIN:
        rc = []
        for s in seeds:
            z = np.load(f"{R}/daily/{scen}_s{s}_{fc}.npz")
            rc.append(pd.Series(z[f"daily__{mth}"][:, 0]).rolling(30).mean().values)
        axs[0].plot(tdates, np.nanmean(rc, 0), color=C[mth], ls=LS[mth], label=mth)
    axs[0].axhline(0.9, color="k", lw=0.6)
    axs[0].set_ylabel("30-day rolling coverage")
    axs[0].set_title(f"(a) {SC[scen]}, LGBM-Q base forecaster, mean over 5 seeds (nominal 0.90)")
    axs[0].legend(frameon=False, ncol=4, loc="lower left")
    axs[0].set_ylim(0.3, 1.0)
    z = np.load(f"{R}/daily/{scen}_s0_{fc}.npz")
    axs[1].plot(tdates, z["alpha_t__ACI"][:, 0], color=C["ACI"], label="ACI (pooled) alpha_t")
    a = z["alpha_t__ACI-HoD"]
    axs[1].plot(tdates, a[:, 24], color=C["ACI-HoD"], label="ACI-HoD alpha_t, slot 12:00-12:30")
    axs[1].plot(tdates, a[:, 4], color=C["ACI-HoD"], ls=":", label="ACI-HoD alpha_t, slot 02:00-02:30")
    axs[1].axhline(0.1, color="k", lw=0.5)
    axs[1].set_ylabel("alpha_t")
    axs[1].set_title("(b) Adapted miscoverage level (seed 0)")
    axs[1].legend(frameon=False, ncol=3)
    fmt_dates(axs[1], (1, 4, 7, 10))
    fig.tight_layout()
    save(fig, "fig05_rolling_coverage")


# ---------------- Fig 5: hour-of-day coverage and width ----------------
def fig_hour(scen="S2_rapid"):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
    hrs = np.arange(48) / 2 + 0.5
    for mth in ["CQR", "Roll-CQR", "ACI", "AgACI", "ACI-HoD", "AgACI-HoD"]:
        hc = [np.load(f"{R}/daily/{scen}_s{s}_{fc}.npz")[f"hour__{mth}"] for s in range(5) for fc in ("lgbm", "qrf", "lstm")]
        axs[0].plot(hrs, np.mean(hc, 0), color=C[mth], ls=LS[mth], label=mth)
        wd = []
        for fc in ("lgbm", "qrf", "lstm"):
            z = np.load(f"{R}/intervals/{scen}_s0_{fc}.npz")
            wd.append((z[f"hi__{mth}"] - z[f"lo__{mth}"]).mean(0))
        axs[1].plot(hrs, np.mean(wd, 0), color=C[mth], ls=LS[mth], label=mth)
    axs[0].axhline(0.9, color="k", lw=0.6)
    axs[0].axvspan(10, 15, color="#eeeeee", lw=0)
    axs[0].set_xlabel("hour of day")
    axs[0].set_ylabel("coverage")
    axs[0].set_title(f"(a) Coverage by half-hour slot, {SC[scen]} (15 runs)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    axs[1].axvspan(10, 15, color="#eeeeee", lw=0)
    axs[1].set_xlabel("hour of day")
    axs[1].set_ylabel("mean width (kW)")
    axs[1].set_title("(b) Interval width by slot (seed 0, 3 forecasters)")
    fig.tight_layout()
    save(fig, "fig04_hour_of_day")


# ---------------- Fig 6: example intervals ----------------
def fig_example(scen="S2_rapid", fc="lgbm"):
    z = np.load(f"{R}/intervals/{scen}_s0_{fc}.npz")
    start = int(np.where(tdates == pd.Timestamp("2013-03-04"))[0][0])
    sl = slice(start, start + 4)
    t = pd.date_range(tdates[start], periods=4 * 48, freq="30min")
    y = z["y"][sl].ravel()
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    for ax, mth in zip(axs, ["CQR", "AgACI", "AgACI-HoD"]):
        lo, hi = z[f"lo__{mth}"][sl].ravel(), z[f"hi__{mth}"][sl].ravel()
        ax.fill_between(t, lo, hi, color=C[mth], alpha=0.25, lw=0, label="90% interval")
        ax.plot(t, z["P"][sl, :, 1].ravel(), color=C[mth], lw=0.8, label="median forecast")
        ax.plot(t, y, color="k", lw=0.6, label="observed net load")
        miss = (y < lo) | (y > hi)
        ax.scatter(t[miss], y[miss], s=4, color="#d62728", zorder=3, label="miss")
        ax.set_title(f"{mth}: cov {1 - miss.mean():.2f}, width {np.mean(hi - lo):.0f} kW")
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axs[0].set_ylabel("net load (kW)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(f"{SC[scen]}, LGBM-Q, seed 0, 4-7 March 2013 (adoption fraction near its final value)", fontsize=8, y=1.02)
    fig.tight_layout()
    save(fig, "fig06_example_intervals")


# ---------------- Fig 7: coverage-width and sunny/cloudy ----------------
def fig_tradeoff():
    t = pd.read_csv(f"{R}/tables/main_by_scenario_method.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    mk = {"S0_static": "o", "S1_moderate": "s", "S2_rapid": "^", "S3_step": "D"}
    for _, r in t.iterrows():
        axs[0].scatter(r.width, r.cov_midday, color=C[r.method], marker=mk[r.scenario], s=16)
    axs[0].axhline(0.9, color="k", lw=0.5)
    for m in MAIN:
        axs[0].scatter([], [], color=C[m], marker="o", s=12, label=m)
    for s in SC:
        axs[0].scatter([], [], color="#555555", marker=mk[s], s=12, label=SC[s])
    axs[0].legend(frameon=False, ncol=2, fontsize=6, loc="lower right")
    axs[0].set_xlabel("mean width (kW)")
    axs[0].set_ylabel("midday coverage (10:00-15:00)")
    axs[0].set_title("(a) Midday coverage vs width (means of 15 runs)")
    s2 = t[t.scenario == "S2_rapid"].set_index("method").loc[MAIN]
    x = np.arange(len(MAIN))
    axs[1].bar(x - 0.2, s2.cov_sunny, 0.4, color="#bd9e39", label="sunny days (k >= 0.8)")
    axs[1].bar(x + 0.2, s2.cov_cloudy, 0.4, color="#5f6b7a", label="cloudy days (k < 0.5)")
    axs[1].axhline(0.9, color="k", lw=0.5)
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(MAIN, rotation=40, ha="right")
    axs[1].set_ylabel("coverage")
    axs[1].set_ylim(0.4, 1.1)
    axs[1].set_title("(b) S2 rapid: coverage on sunny and cloudy days")
    axs[1].legend(frameon=False, loc="upper center", ncol=2)
    fig.tight_layout()
    save(fig, "fig08_tradeoff_sky")


# ---------------- Fig 8: coverage by penetration bin ----------------
def fig_pen():
    p = pd.read_csv(f"{R}/tables/s2_coverage_by_penetration_bin.csv", header=[0, 1])
    p.columns = ["method", "bin", "cov", "cov_sd", "w", "w_sd"]
    p = p.iloc[1:] if not str(p.iloc[0, 1]).replace(".", "").isdigit() else p
    p["bin"] = p["bin"].astype(int)
    labs = ["0.30-0.48", "0.48-0.65", "0.65-0.83", "0.83-1.00"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for m in MAIN:
        q = p[p.method == m].sort_values("bin")
        axs[0].errorbar(q["bin"], q["cov"].astype(float), yerr=q["cov_sd"].astype(float), color=C[m], ls=LS[m], marker="o", ms=2.5, capsize=1.5, label=m)
        axs[1].plot(q["bin"], q["w"].astype(float), color=C[m], ls=LS[m], marker="o", ms=2.5, label=m)
    for ax in axs:
        ax.set_xticks(range(4))
        ax.set_xticklabels(labs)
        ax.set_xlabel("adoption fraction during test (S2 rapid)")
    axs[0].axhline(0.9, color="k", lw=0.5)
    axs[0].set_ylabel("coverage (mean +/- SD, 15 runs)")
    axs[0].set_title("(a) Coverage as penetration grows")
    axs[1].set_ylabel("mean width (kW)")
    axs[1].set_title("(b) Width as penetration grows")
    axs[0].legend(frameon=False, ncol=2, fontsize=6, loc="lower left")
    fig.tight_layout()
    save(fig, "fig07_penetration")


for f in (fig_arch, fig_data, fig_scen, fig_roll, fig_hour, fig_example, fig_tradeoff, fig_pen):
    f()
    print("ok", f.__name__)
