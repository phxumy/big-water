"""Cross-model comparison at identical cycle endpoints and original-water thresholds."""
from residence_figures import DATA, records, col, save, BLUE, RED
import matplotlib.pyplot as plt
import numpy as np
import json


def main():
    from matplotlib import font_manager
    from pathlib import Path
    font=Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"]=[font_manager.FontProperties(fname=str(font)).get_name(),"DejaVu Sans"]
    plt.rcParams["pdf.fonttype"]=42
    scenarios=[
        ("给定回流","transport_cycles.csv","transport_thresholds.csv",RED),
        ("COMSOL 校准回流","transport_fit_cycles.csv","transport_fit_summary.json","#775395"),
        ("理想完全混合","ideal_cycles.csv","ideal_thresholds.csv",BLUE),
        ("五瓣底分层补水","geo3_stratified_petal_refined_cycles.csv","geo3_stratified_petal_refined_thresholds.csv","#40805c")]
    fig,axs=plt.subplots(1,2,figsize=(10.4,4),layout="constrained")
    for name,cycles,thresholds,color in scenarios:
        data=records(DATA/cycles); n=col(data,"cycle"); s=col(data,"S")
        axs[0].semilogy(n,s,".-",ms=3.5,lw=1.6,color=color,label=name)
        if thresholds.endswith(".json"):
            case=json.loads((DATA/thresholds).read_text("utf-8"))["conditional_period_results"][0]
            hours=[v["time_h"] for v in case["thresholds"].values()]
        else:
            limits=records(DATA/thresholds)
            hours=col(limits,"sip_end_s" if "sip_end_s" in limits[0] else "time_s")/3600
        axs[1].plot(range(len(hours)),hours,"o-",ms=4,lw=1.6,color=color,label=name)
    axs[0].set(xlim=(-.2,25),ylim=(1e-8,1.6),xlabel="已完成的换水轮数",ylabel="初始水残留比例 S",
               title="每轮补满并静置后，还剩多少原水？")
    axs[0].axhline(1e-6,color="#67757e",ls=":",lw=1)
    axs[0].legend(fontsize=8)
    axs[1].set(xticks=range(5),xticklabels=["90","99","99.9","99.99","99.9999"],
               xlabel="已排出的初始水（%）",ylabel="首次达到阈值的时间（小时）",
               title="从第一口算起，需要多少小时？",ylim=(-4,252))
    for ax in axs: ax.grid(alpha=.2)
    save(fig,"scenario_comparison")


if __name__=="__main__":
    main()
