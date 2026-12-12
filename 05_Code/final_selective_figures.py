"""Printable figures for the selective-repair experiment, generated from verified summaries."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "07_Experiment_Outputs/06_Final_Selective_Repair"
COHORTS = ["primary_28","additional_2026","retrospective_2025"]
SAMPLES = ["2026 original (28 days)", "2026 additional (156 days)", "2025 retrospective (182 days)"]
POLICIES = ["keep_observed", "replace_adjusted_flags", "replace_when_both_agree"]
LABELS = ["Keep observed", "Replace every adjusted alert", "Replace only on agreement"]
COLORS = ["#797E86", "#116B8F", "#B35223"]
SCENARIOS = ["down_1third", "down_2thirds", "up_1.5x", "up_3x"]


def finish(fig, file):
    for ext in ("png","pdf"):
        fig.savefig(OUT/"Figures"/(file+"."+ext), dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def run():
    (OUT/"Figures").mkdir(exist_ok=True)
    data = pd.read_csv(OUT/"policy_summary.csv")
    data = data[data.population.eq("all_requested")].set_index(["cohort","policy","scenario"])
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.right":False,
                         "axes.spines.top":False, "pdf.fonttype":42})
    fig, panels = plt.subplots(1, 3, figsize=(12, 5.2), sharey=True)
    fig.subplots_adjust(left=.075, right=.98, top=.73, bottom=.27, wspace=.18)
    fig.text(.035,.95,"Automatic replacement can help large spikes and harm smaller changes",size=18,weight="bold")
    fig.text(.035,.885,"Mean of each day’s summed absolute errors across all 48 intervals. Lower is better.",size=11)
    for ax, cohort, label in zip(panels, COHORTS, SAMPLES):
        for k, (policy,color) in enumerate(zip(POLICIES,COLORS)):
            values = [data.loc[(cohort,policy,s),"mean_after"] for s in SCENARIOS]
            ax.bar(np.arange(4)+(k-1)*.25, values,.23, color=color,label=LABELS[k],zorder=3)
        ax.set_title(label, weight="bold", size=12,loc="left",pad=10)
        ax.set_xticks(np.arange(4),["×⅓","×⅔","×1.5","×3"])
        ax.set_ylim(0,32)
        ax.grid(axis="y",alpha=.2)
        ax.set_xlabel("Injected multiplier")
    panels[0].set_ylabel("Mean daily absolute error (bicycles)")
    fig.legend(*panels[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.10),ncol=3,frameon=False)
    fig.text(.035,.045,"Each copy contains one injected change. All requested days count, including unassessed days left unchanged.",size=9.5)
    finish(fig,"01_daily_repair_error")
    fig, axes = plt.subplots(1,2,figsize=(11.5,5.1))
    fig.subplots_adjust(left=.20,right=.94,top=.72,bottom=.24,wspace=.72)
    fig.text(.035,.95,"Agreement reduces automatic edits and sends other alerts to review",size=17,weight="bold")
    fig.text(.035,.885,"Each colored number counts cells automatically selected for replacement.",size=11)
    for ax, scenario, field, title, denominators in [
        (axes[0],"unchanged","auto_other","Unmodified controls changed",["1,344 bins","7,488 bins","7,488 eligible bins"]),
        (axes[1],"up_3x","auto_target","Injected triple counts selected",["28 injections","156 injections","182 injections"])]:
        ys=np.arange(3)[::-1]
        for i, (cohort,y) in enumerate(zip(COHORTS,ys)):
            for k in (1,2):
                n=int(data.loc[(cohort,POLICIES[k],scenario),field])
                pos=y+(.18 if k==1 else -.18)
                ax.barh(pos,n,.30,color=COLORS[k],zorder=3,label=LABELS[k] if i==0 else "_nolegend_")
                ax.text(n+1,pos,str(n),va="center",fontsize=10,weight="bold",color=COLORS[k])
        ax.set_title(title,weight="bold",size=12,loc="left",pad=12)
        ax.set_yticks(ys,[f"{short}\n{den}" for short,den in zip(["2026 original","2026 additional","2025 retrospective"],denominators)],fontsize=9)
        ax.set_xlim(0,105)
        ax.grid(axis="x",alpha=.18)
        ax.set_xlabel("Cells")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.09),ncol=2,frameon=False)
    fig.text(.035,.035,"For 2025, 7,488 of 8,736 control bins were assessable. Agreement changes the repair decisions. Both policies retain the original alerts.",size=9.5)
    finish(fig,"02_auto_edits_and_tradeoff")


if __name__ == "__main__":
    run()
