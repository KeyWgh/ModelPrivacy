"""Draw assets/demo.gif (and demo_zh.gif) from a real run of the quick-start setting.

Usage: PYTHONPATH=. python examples/make_demo_gif.py   (needs ffmpeg)
"""
import subprocess
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from ModelPrivacy import Attacker, Server, Validator, mean_squared_error

INK, MUTED, BG = "#1c2430", "#667085", "#fbfaf7"
OWNER, COPY, SAFE = "#1f4e79", "#c0392b", "#2f8f57"
N, SIGMA = 100, 0.5
P = int(N ** (1 / 3))


def f(x):
    return (2 * x - 1) ** 2


def distill(seed, **defense):
    np.random.seed(seed)
    x_test = np.random.beta(1, 3, 1000)
    a = Attacker("linear", "IID", alg_kwargs=dict(pmax=P, fit_intercept=False),
                 query_kwargs=dict(interval=[0, 1], type="Beta", alpha=1, beta=3))
    a.collect_data(N, Server(model=f, **defense))
    a.train()
    err = Validator(mean_squared_error, x_test, f(x_test)).eval(a.algorithm)
    return a, err


DISGUISE = dict(defend_method="LR", sigma=SIGMA, p=P)
errs = [distill(s, **DISGUISE)[1] for s in range(101)]
seed = int(np.argsort(errs)[50])  # the median run, not the best one
runs = [distill(seed), distill(seed, **DISGUISE)]

TEXT = {
    "en": dict(
        font="Helvetica Neue", out="demo.gif",
        title="Model Privacy: distillation and anti-distillation",
        owner="Teacher model", thief="Student model",
        q="questions", a="answers", count="{} questions",
        heads=["Original answers", "Answers adjusted by Order Disguise"], orig="teacher", copy="student", ans="answers",
        ends=["The student matches the teacher", "The student ends up somewhere else"],
        t2="The same idea with a BERT-based teacher",
        sub="Hate-speech detection: accuracy after 1,000 questions (utility loss up to 0.15)",
        bars=["Teacher", "Student, original answers", "Student, random shuffle", "Student, adaptive misinfo.", "Student, Misleading Shift"],
        coin="coin toss", foot="Information Laundering, ICLR 2021 Spotlight   ·   Model Privacy, JRSS-B 2026"),
    "zh": dict(
        font="Hiragino Sans GB", out="demo_zh.gif",
        title="模型隐私：一张图看懂蒸馏与反蒸馏",
        owner="老师模型", thief="学生模型",
        q="提问", a="回答", count="已提问 {} 次",
        heads=["原始回答", "用 Order Disguise 调整后的回答"], orig="老师", copy="学生", ans="回答",
        ends=["学生和老师一致", "学生偏离了老师"],
        t2="同样的思路，老师模型换成 BERT",
        sub="仇恨言论识别：提问 1000 次后的准确率（效用损失最高 0.15）",
        bars=["老师", "学生：原始回答", "学生：随机打乱", "学生：自适应误导", "学生：Misleading Shift"],
        coin="抛硬币", foot="信息洗涤 ICLR 2021 Spotlight   ·   模型隐私 JRSS-B 2026"),
}
# Read from Figure 5 of the JRSS-B paper (1,000 queries, Toxic Comment data, largest utility loss).
ACC = [90, 83, 82, 77, 52]
ease = lambda t: 1 - (1 - np.clip(t, 0, 1)) ** 3


def scene1(fig, T, t):
    """t in [0, 1]: questions flow until 0.6, then the students are drawn."""
    top = fig.add_axes([0, 0.62, 1, 0.24]); top.set_xlim(0, 100); top.set_ylim(0, 20); top.axis("off")
    for x, label, c in [(6, T["owner"], OWNER), (72, T["thief"], COPY)]:
        top.add_patch(FancyBboxPatch((x, 3), 22, 14, boxstyle="round,pad=0,rounding_size=1.6", fc="white", ec=c, lw=2))
        top.text(x + 11, 10, label, ha="center", va="center", fontsize=15, color=c, linespacing=1.35)
    going = t < 0.6
    for y, word, sign, c in [(13.5, T["q"], -1, COPY), (6.5, T["a"], 1, OWNER)]:
        a, b = (70, 30) if sign < 0 else (30, 70)
        top.annotate("", (b, y), (a, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, alpha=.45))
        top.text(50, y + 1.6, word, ha="center", fontsize=12, color=MUTED)
        if going:
            for k in range(4):
                u = (t * 9 + k / 4) % 1
                top.plot(a + (b - a) * u * .95, y, "o", ms=7, color=c)
    k = int(N * np.clip(t / 0.58, 0, 1))
    top.text(50, 0, T["count"].format(k), ha="center", fontsize=13, color=INK, weight="bold")
    grid = np.linspace(0.001, 0.9, 300)
    for i, (att, _) in enumerate(runs):
        ax = fig.add_axes([0.07 + 0.47 * i, 0.16, 0.40, 0.38], fc=BG)
        ax.set_xlim(0, .9); ax.set_ylim(-1.1, 2.6); ax.set_xticks([]); ax.set_yticks([])
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color("#c9c5ba")
        ax.set_title(T["heads"][i], fontsize=16, color=[INK, SAFE][i], loc="left", pad=8, weight="bold")
        x, y = att.data
        ax.plot(x[:k], y[:k], "o", ms=5, color=MUTED, alpha=.45, mew=0, label=T["ans"])
        ax.plot(grid, f(grid), color=OWNER, lw=5, alpha=.35, label=T["orig"])
        m = int(300 * ease((t - 0.6) / 0.2))
        ax.plot(grid[:m], att.algorithm.predict(grid)[:m], color=COPY, lw=2.4, label=T["copy"])
        if i == 0: ax.legend(frameon=False, fontsize=11, loc="upper right", labelcolor=INK)
        if t > 0.8:
            ax.text(0, -.09, T["ends"][i], transform=ax.transAxes, fontsize=14, color=INK, va="top")


def scene2(fig, T, t):
    fig.text(0.07, 0.80, T["sub"], fontsize=14, color=MUTED)
    ax = fig.add_axes([0.36, 0.14, 0.56, 0.60], fc=BG); ax.axis("off")
    ax.set_xlim(0, 100); ax.set_ylim(4.6, -1.0)
    colors = [OWNER, "#b8b4a8", "#b8b4a8", "#b8b4a8", SAFE]
    for i, (v, c) in enumerate(zip(ACC, colors)):
        w = v * ease((t * 2.2) - i * .12)
        ax.barh(i, w, color=c, height=.62)
        bold = "bold" if i == 4 else "normal"
        ax.text(-2, i, T["bars"][i], ha="right", va="center", fontsize=14, color=INK, weight=bold)
        if w > v * .98: ax.text(v + 1.5, i, f"~{v}%", va="center", fontsize=14, color=INK, weight=bold)
    ax.plot([50, 50], [-.5, 4.4], color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.text(50, -.62, T["coin"], ha="center", fontsize=12, color=INK)


FPS, S1, S2 = 12, 96, 66
for T in TEXT.values():
    plt.rcParams.update({"font.family": [T["font"], "DejaVu Sans"], "axes.unicode_minus": False})
    with tempfile.TemporaryDirectory() as d:
        for i in range(S1 + S2):
            fig = plt.figure(figsize=(10, 6), dpi=100, facecolor=BG)
            first = i < S1
            fig.text(0.07, 0.90, T["title"] if first else T["t2"], fontsize=21, color=INK, weight="bold")
            fig.text(0.07, 0.04, T["foot"], fontsize=11, color=MUTED)
            if first: scene1(fig, T, i / (S1 - 14))
            else: scene2(fig, T, (i - S1) / 30)
            fig.savefig(f"{d}/{i:04d}.png", facecolor=BG); plt.close(fig)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{d}/%04d.png", "-vf",
                        "split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=none", f"assets/{T['out']}"], check=True)
print("median error of the student:", round(errs[seed], 3), "| original answers:", round(runs[0][1], 6))
