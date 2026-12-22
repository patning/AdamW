"""Regenerate Figure 1 as two panels from the original simulation scripts.

The numerical realizations and display selection are unchanged. This layout
is a re-rendering: the original supplied PNG's layout source was unavailable.
Run both data/*/simulate_*.py scripts first. Outputs are created beside this file.
"""
from pathlib import Path
import json
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "adamw-example-matplotlib"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
well = np.load(ROOT / "data/well/well_trajectory.npz")
moment = np.load(ROOT / "data/moment/moment_window.npz")
wm = json.loads((ROOT / "data/well/well_metadata.json").read_text())
mm = json.loads((ROOT / "data/moment/moment_metadata.json").read_text())

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 11, "axes.labelsize": 12, "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5, "axes.linewidth": 0.75,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.facecolor": "white", "path.simplify": False,
})
INK = "#202D38"
NAVY = "#205C86"
TEAL = "#167C73"
ORANGE = "#CC6B27"
GRAY = "#64737E"
fig = plt.figure(figsize=(11.7, 4.15), facecolor="white")

def ftext(x, y, text, size=11, color=INK, **kwargs):
    return fig.text(x, y, text, fontsize=size, color=color, **kwargs)

ftext(.065, .95, r"Two-well model: $\eta=0.04$, $\lambda=0.01$, $v_n=4$", 12.3, GRAY)
ftext(.565, .95, r"Quadratic model: $p=1.5$, $\eta=0.01$, $\lambda=0.02$", 12.3, GRAY)

ax = fig.add_axes([.065, .22, .395, .66])
t, x = well["t"], well["x"]
ax.axhline(0, color="#BAC4CC", lw=.7, zorder=0)
ax.axhline(3, color=TEAL, lw=.8, ls=(0,(4,4)), alpha=.75, zorder=0)
ax.plot(t, x, color=NAVY, lw=.85, zorder=3)
hit = wm["first_target_hit"]
ax.axvline(hit["time"], color=TEAL, ls=(0,(3,3)), lw=.9, alpha=.8)
ax.scatter([hit["time"]], [hit["x"]], s=28, color=TEAL, edgecolors="white", linewidths=.5, zorder=6)
ax.annotate("First lower-loss hit\n" + rf"$t={hit['time']:.2f}$",
            xy=(hit["time"],hit["x"]), xytext=(1000,1.00),
            fontsize=11.5, color=TEAL, ha="center",
            arrowprops=dict(arrowstyle="->",color=TEAL,lw=.85,connectionstyle="arc3,rad=-.08"))
ax.text(170,-.68,r"Long residence near $x=0$",color=NAVY,fontsize=11.5)
ax.text(1935,3.49,"Lower well",color=TEAL,fontsize=11.5,ha="right")
ax.set(xlim=(0,2000),ylim=(-.92,3.96),xticks=[0,500,1000,1500,2000],yticks=[0,1,2,3],
       xlabel=r"Accumulated time $t_n=n\eta$",ylabel=r"Position $x_n$")
ax.spines[["top","right"]].set_visible(False)
ax.tick_params(direction="out", length=3, width=.65)

# Exact objective inset. Shading denotes only the plotted subset of x>2,F(x)<0.
ins = ax.inset_axes([.100,.575,.405,.37])
gx, gy = well["landscape_x"], well["landscape_F"]
mask = (gx>=-.45)&(gx<=3.85)
ins.axhline(0,color="#C0C8CD",lw=.6)
target = (gx>2)&(gy<0)&mask
ins.fill_between(gx,gy,0,where=target,color="#C7E5DC",alpha=.85)
ins.plot(gx[mask],gy[mask],color=INK,lw=1.05)
ins.scatter([0,1,3],[0,wm["F_1"],wm["F_3"]],s=[14,12,16],
            c=[NAVY,GRAY,TEAL],zorder=4)
ins.set(xlim=(-.45,3.85),ylim=(-.68,.27),xticks=[0,1,3],yticks=[-.5,0])
ins.set_title(r"Two-well objective $F(x)$", fontsize=10.5,pad=4)
ins.text(3.74,-.61,r"$x$",fontsize=10,ha="right")
ins.spines[["top","right"]].set_visible(False)
ins.tick_params(labelsize=9,length=2,width=.6,pad=1.5)
ins.patch.set_facecolor("white")

cx = fig.add_axes([.575, .22, .395, .66])
rel=moment["t_relative"]
r=2.
full=moment["distance"]/r
position=np.abs(moment["x"])/r
cx.axhspan(0,1,color="#EDF5F2",zorder=-2)
cx.axhline(1,color=GRAY,lw=.85,ls=(0,(4,3)),zorder=1)
cx.axvline(0,color="#B8C6CF",lw=.85,ls=(0,(2,3)),zorder=0)
cx.plot(rel,full,color=NAVY,lw=1.25,label=r"Full state: $\|z_n-e\|/r$",zorder=3)
cx.plot(rel,position,color=ORANGE,lw=1.45,label=r"Position: $|x_n|/r$",zorder=4)
event_index=int(np.flatnonzero(np.isclose(rel,0))[0])
cx.scatter([0],[full[event_index]],s=26,color=NAVY,edgecolors="white",linewidths=.5,zorder=5)
cx.annotate("Rare squared-gradient\nfluctuation",xy=(0,full[event_index]),xytext=(-4.6,8.1),
            fontsize=11.5,color=NAVY,ha="left",
            arrowprops=dict(arrowstyle="->",color=NAVY,lw=.85,connectionstyle="arc3,rad=-.12"))
cx.text(8.55,1.27,"Illustrated exit threshold",fontsize=10.6,color=GRAY,ha="right")
cx.annotate(r"Position stays within $0.075r$",xy=(5,position[np.argmin(abs(rel-5))]),
            xytext=(1.75,3.05),fontsize=11.1,color=ORANGE,
            arrowprops=dict(arrowstyle="->",color=ORANGE,lw=.85,connectionstyle="arc3,rad=.16"))
cx.legend(loc="upper right",frameon=False,fontsize=11.2,handlelength=1.6,handletextpad=.5,
          borderaxespad=.2)
cx.set(xlim=(-5,9),ylim=(-.5,12.2),xticks=[-5,0,5,9],yticks=[0,1,5,10],
       xlabel=r"Time relative to the fluctuation, $t_n-t_*$",ylabel="Normalized deviation")
cx.spines[["top","right"]].set_visible(False)
cx.tick_params(direction="out",length=3,width=.65)

ftext(.065,.025,r"Target: $x_n>2$, $F(x_n)<0$. The inset shows the loss landscape.",11.3,GRAY)
ftext(.575,.025,r"$e=(0,0,\sigma^2)$, $\sigma^2\simeq13.3543$, $r=2$, $t_*=287.50$.",11.3,GRAY)

fig.savefig(ROOT / "AdamW_example.png", dpi=320)
fig.savefig(ROOT / "AdamW_example.pdf", metadata={
    "Title": "Prolonged residence, well entry, and full-state exit",
    "Subject": "Two-panel re-rendering of the original seeded simulations",
    "CreationDate": None, "ModDate": None,
})
plt.close(fig)
print("Wrote AdamW_example.png and AdamW_example.pdf")
