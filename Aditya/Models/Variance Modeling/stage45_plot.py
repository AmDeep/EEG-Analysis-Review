"""Plot the trade-off using only published aggregate data."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT=Path("stage45_reference")


def main():
    data=pd.read_csv(OUT/"screen.csv").query("montage=='common28' and target!=site")
    virtual=pd.read_csv(OUT/"personalized.csv").query("model=='strict'")
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.975,top=.82,bottom=.19,wspace=.08,hspace=.17)
    fig.text(.09,.93,"Can a reference follow baseline EEG and stay stable afterward?",
             fontsize=17,weight="bold",color="#122e45")
    fig.text(.09,.88,"Each dot is one alternative scalp electrode. The diamond is a personalized blend of eight electrodes.",
             fontsize=11,color="#365669")
    for i,cohort in enumerate(["Zhao","Tiemann"]):
        for j,target in enumerate(["C3","Cz","C4"]):
            ax=axes[i,j]
            d=data[(data.cohort==cohort)&(data.target==target)]
            v=virtual[(virtual.cohort==cohort)&(virtual.target==target)]
            ax.fill_between([.6,1],-5,5,color="#b8e6ce",zorder=0)
            ax.axhline(0,color="#8494a0",lw=.7)
            ax.grid(axis="y",lw=.45,color="#dce5ed")
            ax.set_axisbelow(True)
            ax.scatter(d["corr"],d.sd_pct,s=27,color="#1b5e85",alpha=.83)
            ax.scatter(v.match,v.sd_pct,s=78,marker="D",color="#d95715",edgecolor="white",zorder=5)
            top=d.loc[d["corr"].idxmax()]
            ax.annotate(top.site,(top["corr"],top.sd_pct),xytext=(-6,9),textcoords="offset points",
                        ha="right",fontsize=9,weight="bold",color="#174461")
            ax.set(xlim=(-.55,1),ylim=(-10,69),xticks=[-.5,0,.3,.6,.9])
            if not i:
                ax.set_title("Target "+target,fontsize=12,weight="bold")
            if not j:
                ax.set_ylabel(cohort+"\nChange in voltage SD (%)")
            ax.spines[["top","right"]].set_visible(False)
    fig.text(.52,.115,"Correlation with the target before stimulation",ha="center",fontsize=11)
    fig.text(.09,.045,"Green = correlation at least 0.60 and SD change within 5%. A stable SD can still hide a time-locked response.",
             fontsize=10,color="#365669")
    fig.savefig(OUT/"reference_screen.png",dpi=160)


if __name__=="__main__":
    main()
