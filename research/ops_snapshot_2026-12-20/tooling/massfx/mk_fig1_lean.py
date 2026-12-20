import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding='utf-8').read()
def R(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:70]); s = s.replace(a, b)
K = 7.2047 / 13.0      # house width 183 mm / original 13 in
R('ROOT = Path(__file__).resolve().parents[2]', 'ROOT = Path("/mnt/c/Dev/houfin-range-model")')
R('sys.path.insert(0, str(Path(__file__).resolve().parent))', 'sys.path.insert(0, str(ROOT / "scripts/viz"))')
R('plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})', 'plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6})')
R('fig = plt.figure(figsize=(13, 10.5))', 'fig = plt.figure(figsize=(7.2047, 7.2047 * 10.5 / 13))')
R('edgecolor="#666666", linewidth=.45)', 'edgecolor="#666666", linewidth=.3)')
R('linestyle=(0, (4, 3)), linewidth=.8)', 'linestyle=(0, (4, 3)), linewidth=.5)', 1)
# panel a title + letter
R('ax.set_title("A  Published distribution estimates", loc="left", fontweight="bold", fontsize=15, pad=22)',
  'ax.set_title("Published distribution estimates", loc="left", fontsize=6.5, pad=12)\n'
  '    ax.annotate("a", xy=(0, 1), xycoords="axes fraction", xytext=(-9, 12), textcoords="offset points", fontsize=8, fontweight="bold", va="baseline")')
R('fontsize=9, color="#555555", va="bottom")', 'fontsize=5, color="#555555", va="bottom")')
R('fontsize=9, columnspacing=1.2, handlelength=1.3)', 'fontsize=5.5, columnspacing=1.2, handlelength=1.3)')
R('"B  Relative abundance"', '"Relative abundance"')
R('if label.startswith("B"):', 'if label == "Relative abundance":')
R('ax.set_title(label, loc="left", fontweight="bold", fontsize=15, pad=12)',
  'ax.set_title(label, loc="left", fontsize=6.5, pad=7)\n'
  '        ax.annotate("b", xy=(0, 1), xycoords="axes fraction", xytext=(-9, 7), textcoords="offset points", fontsize=8, fontweight="bold", va="baseline")')
R('margin = .025 if label.startswith("B") else .07', 'margin = .025')
R('cb.ax.tick_params(labelsize=8, length=3)', 'cb.ax.tick_params(labelsize=5, length=2)')
R('cb.set_label("P(occupied)" if label.startswith("A") else "Relative abundance bands", fontsize=10, labelpad=3)',
  'cb.set_label("Relative abundance bands", fontsize=5.5, labelpad=2)')
R('fig.text(.035, .455, "C  Competing histories", fontsize=15, fontweight="bold")',
  'fig.text(.035, .455, "c", fontsize=8, fontweight="bold"); fig.text(.06, .455, "Competing histories", fontsize=6.5)')
R('label="Missing prediction (A, B)"', 'label="Missing prediction (a, b)"')
R('loc="lower left", bbox_to_anchor=(.035, .477), ncol=2, frameon=False, fontsize=9)', 'loc="lower left", bbox_to_anchor=(.035, .477), ncol=2, frameon=False, fontsize=5.5)')
R('ax.set_title(title, fontsize=12, pad=5)', 'ax.set_title(title, fontsize=6, pad=3)')
R('arrowstyle="-|>", mutation_scale=13,\n                                linewidth=1.8,', 'arrowstyle="-|>", mutation_scale=7,\n                                linewidth=1.0,')
R('pe.Stroke(linewidth=3.5, foreground="white")', 'pe.Stroke(linewidth=2.0, foreground="white")')
R('arrowstyle="-|>", mutation_scale=17, linewidth=1.5, color="#444444"', 'arrowstyle="-|>", mutation_scale=9, linewidth=.8, color="#444444"')
R('ncol=2, frameon=False, fontsize=10,', 'ncol=2, frameon=False, fontsize=5.5,')
R('out = ROOT / "figures/external/continental_pattern_histories"', 'out = Path("/mnt/e/Publications/Range Limits/Figures/candidate_2026-12-08/lean/fig1_continental_pattern_histories")')
R('for extension in ("png", "pdf"):\n        fig.savefig(out.with_suffix("."+extension), dpi=300, facecolor="white")',
  'for extension in ("png",):\n        fig.savefig(out.with_suffix("."+extension), dpi=600, facecolor="white")')
R('"**Continental distribution and abundance admit contrasting demographic histories.** "', '"**Fig. 1 | Continental distribution and abundance admit contrasting demographic histories.** "')
for a, b in (('classifications in C are hypothesized rather than inferred from A or B', 'classifications in c are hypothesized rather than inferred from a or b'),
             ('"(A) Published', '"**a**, Published'), ('"(B) eBird', '"**b**, eBird'), ('"(C) Schematic', '"**c**, Schematic'),
             ('Gray land in A indicates', 'Gray land in a indicates'), ('and in B indicates', 'and in b indicates'),
             ('neither published range in A is', 'neither published range in a is'), ('zero abundance in B is', 'zero abundance in b is')):
    R(a, b)
open(dst, 'w', encoding='utf-8').write(s); print('ok')
