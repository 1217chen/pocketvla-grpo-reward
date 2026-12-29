# -*- coding: utf-8 -*-
"""GRPO 奖励单变量消融 · 对比出图（图片证据硬要求）

三臂：A = SFT 不做 RL；B = GRPO + 原版奖励 v1；C = GRPO + 改进奖励 v2（够球进度分）
输出：fig1_成功率对比.png / fig2_失败归因对比.png / fig3_grpo训练曲线.png
运行：python make_compare_figs.py（在仓库根目录下运行）
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent.parent

ARMS = {
    "A 臂 SFT\n(不做 RL)": ROOT / "outputs_sft_3m" / "eval" / "eval_report.json",
    "B 臂 GRPO\n原版奖励 v1": ROOT / "exp_grpo_reward" / "orig" / "eval" / "eval_report.json",
    "C 臂 GRPO\n改进奖励 v2": ROOT / "exp_grpo_reward" / "shaped" / "eval" / "eval_report.json",
}

reps = {}
for name, p in ARMS.items():
    if not p.is_file():
        raise FileNotFoundError(f"缺少评测报告（臂还没跑完？）: {p}")
    reps[name] = json.loads(p.read_text(encoding="utf-8"))

names = list(reps)
colors = ["#888888", "#4477AA", "#CC6677"]

# ---- fig1: 成功率 / 抓取率 对比 ----
fig, ax = plt.subplots(figsize=(8, 5))
x = range(len(names))
succ = [reps[n]["success_rate"] * 100 for n in names]
grasp = [reps[n]["grasp_rate"] * 100 for n in names]
b1 = ax.bar([i - 0.18 for i in x], succ, 0.36, label="放置成功率 (%)", color=colors)
b2 = ax.bar([i + 0.18 for i in x], grasp, 0.36, label="抓对球率 (%)", color=colors, alpha=0.55)
for bars in (b1, b2):
    for b in bars:
        ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=10)
ax.set_xticks(list(x)); ax.set_xticklabels(names)
ax.set_ylabel("%"); ax.set_ylim(0, 105)
ax.set_title("GRPO 奖励单变量消融：成功率对比（同一 test.npz 500 场景，seed=42）")
ax.legend(); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "fig1_成功率对比.png", dpi=150)

# ---- fig2: 失败归因对比 ----
fig, ax = plt.subplots(figsize=(8, 5))
buckets = [("never_grasped", "没抓到", "#AA3355"),
           ("grasped_wrong", "抓错球", "#EECC66"),
           ("grasped_but_not_placed", "抓到没放进", "#99DDFF")]
for i, n in enumerate(names):
    ft = reps[n]["failure_taxonomy"]
    bottom = 0
    for key, label, c in buckets:
        v = ft.get(key, 0)
        ax.bar(i, v, 0.5, bottom=bottom, color=c, label=label if i == 0 else None)
        if v > 0:
            ax.annotate(str(v), (i, bottom + v / 2), ha="center", va="center", fontsize=10)
        bottom += v
ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
ax.set_ylabel("失败回合数")
ax.set_title("失败归因对比（总失败 = 500 − 成功数；判定标准三臂一致）")
ax.legend(); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "fig2_失败归因对比.png", dpi=150)

# ---- fig3: GRPO 训练曲线（B vs C）----
logs = {"B 臂 v1": ROOT / "exp_grpo_reward" / "orig" / "grpo_log.json",
        "C 臂 v2": ROOT / "exp_grpo_reward" / "shaped" / "grpo_log.json"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for name, p in logs.items():
    if not p.is_file():
        raise FileNotFoundError(f"缺少训练日志: {p}")
    log = json.loads(p.read_text(encoding="utf-8"))
    its = [e["iteration"] for e in log]
    axes[0].plot(its, [e["mean_reward"] for e in log], marker=".", label=name)
    axes[1].plot(its, [e["group_success"] for e in log], marker=".", label=name)
axes[0].set_title("组平均奖励（训练场景）"); axes[1].set_title("组成功率（训练场景）")
for ax in axes:
    ax.set_xlabel("GRPO 迭代"); ax.grid(alpha=0.3); ax.legend()
fig.suptitle("GRPO 训练曲线：B 臂 vs C 臂（其余参数逐项冻结）")
fig.tight_layout(); fig.savefig(OUT / "fig3_grpo训练曲线.png", dpi=150)

# ---- 数字汇总（供 README 引用）----
summary = {}
for n in names:
    r = reps[n]
    summary[n] = {"success_rate": r["success_rate"], "grasp_rate": r["grasp_rate"],
                  "failure_taxonomy": r["failure_taxonomy"],
                  "per_color": {k: v["success_rate"] for k, v in r["per_color"].items()}}
(OUT / "compare_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=1))
print("figures saved to", OUT)
