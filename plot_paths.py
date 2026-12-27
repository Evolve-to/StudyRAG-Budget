import matplotlib.pyplot as plt
import matplotlib as mpl
import json
from common import E

mpl.rcParams.update(
    {
        "font.family": ["Times New Roman", "SimSun"],
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
    }
)
r = json.loads((E / "paths.json").read_text())
fig, axs = plt.subplots(1, 3, figsize=(9.4, 3.35), sharey=True)
for ax, n, t, data in zip(
    axs, [1215, 1215, 1579], ["印地语主测", "同文扩展库", "中文迁移"], r["tests"].values()
):
    for key, col, label, m in zip(
        ["wide", "support", "deep", "matched"],
        ["#095c64", "#be5026", "#223d5b", "#84739d"],
        ["分散补读", "相关性触发", "集中补读", "集中补读（等估算时延）"],
        "os^D",
    ):
        y = [100 * (a[key][0][-1] - a[key][0][-2]) / n for a in data.values()]
        ax.plot(
            [10, 20, 30, 40],
            y,
            color=col,
            label=label,
            marker=m,
            ls="--" if key == "matched" else "-",
            lw=1.7,
            ms=4.8,
        )
    ax.set(title=t, xticks=[10, 20, 30, 40], xlabel="基准补读比例 / %", ylim=(0, 7))
    ax.grid(axis="y", color="#dfdfdf", lw=0.6)
axs[0].set_ylabel("相对首段的增幅 / 百分点")
fig.legend(
    *axs[0].get_legend_handles_labels(), ncol=4, loc="lower center", frameon=False
)
from matplotlib.font_manager import FontProperties

for obj in fig.findobj(mpl.text.Text):
    if any(ord(ch) > 255 for ch in obj.get_text()):
        obj.set_fontproperties(
            FontProperties(fname="C:/Windows/Fonts/simsun.ttc", size=11)
        )
fig.tight_layout(rect=[0, 0.115, 1, 1])
fig.savefig(E / "paths.png", dpi=420, bbox_inches="tight", pad_inches=0.04)
