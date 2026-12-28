#!/usr/bin/env python3
"""Read-only analysis of the frozen ApacheJIT commit-message dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

EXPECTED = "2a97ce70f70a06037161d046accd0a1f3121dc8eb77662ee53e593450c927d01"
KEYS = ["project", "commit_id"]
COLS = KEYS + ["buggy", "commit_message", "commit_message_clean"]
COLORS = {"Original": "#446988", "Cleaned": "#cf743d"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.labelsize": 10,
    "axes.titlesize": 12, "figure.titlesize": 14,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})

def fingerprint(df: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for row in df[KEYS + ["commit_message_clean"]].itertuples(index=False, name=None):
        digest.update((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    return digest.hexdigest()

def verify_exports(df: pd.DataFrame, root: Path) -> None:
    """Verify five relevant columns; intentionally do not treat CSV code arrays as authoritative."""
    csv = pd.read_csv(root / "apachejit_commit_messages_preprocessed.csv",
                      usecols=COLS, keep_default_na=False,
                      dtype={k: str for k in KEYS + ["commit_message", "commit_message_clean"]})
    pd.testing.assert_frame_equal(csv[COLS], df[COLS], check_dtype=False)
    sample = pd.read_csv(root / "samples/apachejit_commit_messages_preprocessed_sample_150.csv",
                         usecols=COLS, keep_default_na=False,
                         dtype={k: str for k in KEYS + ["commit_message", "commit_message_clean"]})
    assert len(sample) == 150 and not sample.duplicated(KEYS).any()
    assert sample["project"].nunique() == 15 and sample.groupby("project").size().eq(10).all()
    lookup = df.set_index(KEYS)
    pd.testing.assert_frame_equal(sample.set_index(KEYS)[COLS[2:]],
                                  lookup.loc[sample.set_index(KEYS).index, COLS[2:]], check_dtype=False)
    print("PASS: Full CSV and sample message columns, keys and labels match the final Parquet.")

def save(fig, path: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(path / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)

def analyze(df: pd.DataFrame, out: Path) -> None:
    assert len(df) == 106674 and df["project"].nunique() == 15
    assert not df[KEYS].isna().any().any() and not df.duplicated(KEYS).any()
    assert not df[["commit_message", "commit_message_clean"]].isna().any().any()
    actual = fingerprint(df)
    if actual != EXPECTED:
        raise ValueError(f"Unexpected final cleaned-message fingerprint: {actual}")
    out.mkdir(parents=True, exist_ok=True)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    original, cleaned = df["commit_message"], df["commit_message_clean"]
    metrics = {
        "characters": {"Original": original.str.len(), "Cleaned": cleaned.str.len()},
        "words": {"Original": original.str.split().str.len(), "Cleaned": cleaned.str.split().str.len()},
    }
    desc, freq, impact = [], [], []
    for unit, series in metrics.items():
        for version, s in series.items():
            q = s.quantile([.25,.5,.75,.90,.95,.99,.999])
            desc.append({"metric":unit, "version":version, "count":len(s), "total":int(s.sum()),
                         "mean":s.mean(), "std_sample":s.std(ddof=1), "min":int(s.min()),
                         "p25":q[.25], "median":q[.5], "p75":q[.75], "p90":q[.90],
                         "p95":q[.95], "p99":q[.99], "p99_9":q[.999], "max":int(s.max())})
            for length, count in s.value_counts().sort_index().items():
                freq.append({"metric":unit,"version":version,"length":int(length),"count":int(count)})
        a,b = series["Original"],series["Cleaned"]
        impact.append({"metric":unit,"original_total":int(a.sum()),"cleaned_total":int(b.sum()),
                       "reduction_pct":100*(1-b.sum()/a.sum()),
                       "retention_pct":100*b.sum()/a.sum(),
                       "decreased_messages":int(b.lt(a).sum()),"unchanged_length_messages":int(b.eq(a).sum()),
                       "increased_messages":int(b.gt(a).sum())})
    desc_df=pd.DataFrame(desc); impact_df=pd.DataFrame(impact)
    desc_df.to_csv(out/"descriptive_statistics.csv",index=False,float_format="%.6f")
    pd.DataFrame(freq).to_csv(out/"length_distributions.csv",index=False)
    impact_df.to_csv(out/"cleaning_impact.csv",index=False,float_format="%.6f")
    placeholders=[]
    for p in ("ISSUE","URL","EMAIL"):
        cnt=cleaned.str.count(r"\["+p+r"\]")
        placeholders.append({"placeholder":f"[{p}]","occurrences":int(cnt.sum()),
                             "messages":int(cnt.gt(0).sum()),"message_coverage_pct":100*cnt.gt(0).mean()})
    p_df=pd.DataFrame(placeholders)
    p_df.to_csv(out/"placeholder_statistics.csv",index=False,float_format="%.6f")
    counts={"rows":len(df),"projects":int(df.project.nunique()),
            "original_empty":int(original.eq("").sum()),"cleaned_empty":int(cleaned.eq("").sum()),
            "changed_messages":int(original.ne(cleaned).sum()),"unchanged_messages":int(original.eq(cleaned).sum()),
            "fingerprint":actual}
    (out/"dataset_summary.json").write_text(json.dumps(counts,indent=2)+"\n",encoding="utf-8")
    # Figure 1: shared bins, full-dataset denominator, explicit clipped-view threshold.
    fig,axs=plt.subplots(1,2,figsize=(11,4.6))
    for ax,(unit,series) in zip(axs,metrics.items()):
        p99=max(s.quantile(.99) for s in series.values())
        step=20 if unit=="characters" else 2
        upper=int(np.ceil(p99/step)*step)
        bins=np.arange(0,upper+step,step)
        for version,s in series.items():
            ax.hist(s,bins=bins,weights=np.full(len(s),100/len(s)),histtype="stepfilled",
                    alpha=.31,color=COLORS[version],label=version)
            ax.hist(s,bins=bins,weights=np.full(len(s),100/len(s)),histtype="step",
                    color=COLORS[version],linewidth=1.3)
        ax.set(title=f"({ 'a' if unit=='characters' else 'b' }) {unit.capitalize()}",xlabel=f"{unit.capitalize()} per message",
               ylabel="Messages (% of full dataset)",xlim=(0,upper))
        ax.yaxis.set_major_formatter(PercentFormatter(100));ax.grid(axis="y",alpha=.2)
        tails=" · ".join(f"{k}: {(s>upper).sum():,}" for k,s in series.items())
        ax.text(.98,.96,f"Beyond displayed range\n{tails}",ha="right",va="top",transform=ax.transAxes,fontsize=8,color="#454545")
    axs[0].legend(loc="upper center",frameon=False)
    fig.suptitle("Commit-message length distributions")
    fig.text(.5,.015,"Common bins within each panel; the display extends to the rounded larger 99th percentile. Tail counts are reported; no rows are excluded from the denominator.",ha="center",fontsize=8,wrap=True)
    fig.tight_layout(rect=[0,.07,1,.94]);save(fig,figures,"01_length_histograms")
    # Figure 2: empirical cumulative distributions across the entire range.
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    for ax,(unit,series) in zip(axs,metrics.items()):
        maxlen=max(int(s.max()) for s in series.values())
        for version,s in series.items():
            z=s.value_counts().sort_index(); vals=np.r_[0,z.index.to_numpy(),maxlen]
            cumulative=np.r_[0,100*z.cumsum().to_numpy()/len(s),100]
            ax.step(vals,cumulative,where="post",color=COLORS[version],label=version,linewidth=1.9)
        ax.set_xscale("symlog",linthresh=1)
        ax.set(title=f"({ 'a' if unit=='characters' else 'b' }) {unit.capitalize()}",xlabel=f"{unit.capitalize()} per message (symmetric log scale)",ylabel="Cumulative proportion (%)",ylim=(0,102),xlim=(0,maxlen))
        ax.yaxis.set_major_formatter(PercentFormatter(100));ax.grid(alpha=.2);ax.legend(loc="lower right",frameon=False)
    fig.suptitle("Empirical cumulative distribution of message lengths")
    fig.text(.5,.025,"Full dataset; the symmetric logarithmic x-axis retains zero-length messages and long right tails.",ha="center",fontsize=9)
    fig.tight_layout(rect=[0,.07,1,.94]);save(fig,figures,"02_length_ecdf")
    # Figure 3: box plots; outlier counts indicated, not drawn.
    fig,axs=plt.subplots(1,2,figsize=(10.5,3.8))
    for ax,(unit,series) in zip(axs,metrics.items()):
        data=[series[k] for k in ("Original","Cleaned")]
        bp=ax.boxplot(data,orientation="horizontal",tick_labels=["Original","Cleaned"],showfliers=False,patch_artist=True,medianprops={"color":"#17272f","linewidth":1.8},widths=.5)
        for patch,version in zip(bp["boxes"],("Original","Cleaned")):
            patch.set(facecolor=COLORS[version],alpha=.5,edgecolor=COLORS[version])
        ax.invert_yaxis();ax.set(title=f"({ 'a' if unit=='characters' else 'b' }) {unit.capitalize()}",xlabel=f"{unit.capitalize()} per message");ax.grid(axis="x",alpha=.2)
        for j,s in enumerate(data,1):
            q1,q3=s.quantile([.25,.75]);iqr=q3-q1
            n=((s<q1-1.5*iqr)|(s>q3+1.5*iqr)).sum()
            ax.text(.98,.82 if j==1 else .30,f"Outside fences: {n:,}",ha="right",va="center",transform=ax.transAxes,fontsize=8,color="#454545")
    fig.suptitle("Central tendency and dispersion")
    fig.text(.5,.025,"Boxes show the interquartile range; medians are dark lines; whiskers use 1.5×IQR. Outlying points are not drawn.",ha="center",fontsize=9)
    fig.tight_layout(rect=[0,.08,1,.94]);save(fig,figures,"03_length_boxplots")
    # Figure 4: placeholder occurrences and distinct messages.
    fig,ax=plt.subplots(figsize=(8.4,4.6))
    pos=np.arange(len(p_df));w=.34
    for off,col,color,label in [(-w/2,"occurrences","#446988","Occurrences"),(w/2,"messages","#cf743d","Messages containing placeholder")]:
        bars=ax.bar(pos+off,p_df[col],width=w,color=color,label=label)
        ax.bar_label(bars,labels=[f"{v:,}" for v in p_df[col]],padding=3,fontsize=9)
    ax.set(xticks=pos,xticklabels=p_df.placeholder,ylabel="Count",ylim=(0,90000));ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"));ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True);ax.legend(frameon=False,loc="upper right")
    fig.suptitle("Placeholder frequency and message coverage")
    fig.text(.5,.025,"A message may contain multiple occurrences and more than one placeholder type.",ha="center",fontsize=9)
    fig.tight_layout(rect=[0,.07,1,.94]);save(fig,figures,"04_placeholder_frequency")
    report=("APACHEJIT — FINAL COMMIT-MESSAGE STATISTICS\n"
           "Frozen cleaner: 383ae7606fe159aea5ab9f51398d4a023a1181c0\n"
           "Characters = Python Unicode code points; words = whitespace-separated units.\n"
           "All rows included; sample standard deviation; pandas linear quantiles.\n\n"
           +json.dumps(counts,indent=2)+"\n\nDESCRIPTIVE STATISTICS\n"
           +desc_df.to_string(index=False,float_format=lambda v:f"{v:.3f}")
           +"\n\nCLEANING IMPACT\n"+impact_df.to_string(index=False,float_format=lambda v:f"{v:.3f}")
           +"\n\nPLACEHOLDERS\n"+p_df.to_string(index=False,float_format=lambda v:f"{v:.3f}")+"\n")
    (out/"final_statistics.txt").write_text(report,encoding="utf-8")
    print(report)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=Path("outputs/apachejit_commit_messages_preprocessed.parquet"))
    parser.add_argument("--output",type=Path,default=Path("outputs/investigation/final_commit_message_statistics"))
    parser.add_argument("--validate-exports",action="store_true",help="Compare final CSV and sample message columns with Parquet.")
    args=parser.parse_args()
    df=pd.read_parquet(args.input,columns=COLS)
    if args.validate_exports:verify_exports(df,args.input.parent)
    analyze(df,args.output)

if __name__=="__main__":
    main()