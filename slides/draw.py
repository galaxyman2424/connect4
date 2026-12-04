import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrow
for f in fm.findSystemFonts():
    if "OpenSans" in f: fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "Open Sans"
RED, YEL, BLUE, EMPTY = "#D62828", "#F2B705", "#1D4E89", "#FFFFFF"
GREEN, GOLD, GREY = "#1B8A3A", "#111111", "#555555"

def grid(moves):
    g = [[0] * 7 for _ in range(6)]; h = [0] * 7; last = None
    for i, ch in enumerate(moves):
        c = int(ch) - 1; g[h[c]][c] = 1 + i % 2; last = (h[c], c); h[c] += 1
    return g, h, last

def board(ax, moves, ring=None, marks=(), top=1.75):
    g, h, last = grid(moves)
    ax.add_patch(FancyBboxPatch((-0.5, -0.5), 7, 6, boxstyle="round,pad=0.08,rounding_size=0.25", fc=BLUE, ec="none"))
    for r in range(6):
        for c in range(7):
            col = {0: EMPTY, 1: RED, 2: YEL}[g[r][c]]
            ax.add_patch(Circle((c, r), 0.4, fc=col, ec="#0B2E55", lw=1.2))
    if ring:
        r, c = ring
        ax.add_patch(Circle((c, r), 0.47, fc="none", ec=GOLD, lw=4.5))
    for c in range(7):
        ax.text(c, -0.95, str(c + 1), ha="center", va="center", fontsize=20, color=GREY, fontweight="bold")
    for c, label, color in marks:
        r = h[c]
        y0 = 5.95
        ax.add_patch(FancyArrow(c, y0 + 0.55, 0, -0.45, width=0.16, head_width=0.5, head_length=0.3, length_includes_head=True, fc=color, ec=color))
        ax.text(c, y0 + 0.85, label, ha="center", va="bottom", fontsize=24, color=color, fontweight="bold")
    ax.set_xlim(-0.7, 6.7); ax.set_ylim(-1.3, 6.15 + top); ax.set_aspect("equal"); ax.axis("off")

def save(name, moves, ring=None, marks=(), top=1.75):
    fig = plt.figure(figsize=(4.0, 4.0 * (7.45 + top) / 7.4), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); board(ax, moves, ring, marks, top)
    fig.savefig(name, transparent=True); plt.close(fig)

pos = "226512434446"
# Pons: column 6 -> opponent (yellow) wins with column 4 or 6
g, h, _ = grid(pos + "6"); save("trap_pons_v3.png", pos + "6", ring=(h[5] - 1, 5),
     marks=[(3, "wins", GREEN), (5, "wins", GREEN)])
g, h, _ = grid(pos + "4"); save("trap_net_v3.png", pos + "4", ring=(h[3] - 1, 3),
     marks=[(5, "only win", GREEN), (1, "they played", "#B00020")])
# ensemble position (red to move): nets 1 & 3 -> column 5 (wins), net 2 -> column 2 (loses)
save("ens_board_v3.png", "323325423533", marks=[(4, "Nets 1+3", GREEN), (1, "Net 2", "#B00020")])
print("ok")
