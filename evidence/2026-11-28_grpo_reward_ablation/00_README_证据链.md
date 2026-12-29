# 证据链：GRPO 奖励单变量消融（2026-11-28）

## 实验问题

PocketVLA 闭环失败大户是"没抓到"（SFT 基线 500 场景：never grasped=133 / wrong ball=5 / not placed=18，占失败 85%）。
原版 GRPO 奖励（`pvla\grpo.py` `_episode_reward` v1）与"抓"相关的只有稀疏终局开关（抓对 +0.2 / 抓错 −0.3），
够球过程零信号。**假设：给"够球进度"加分可以缩小 never_grasped 桶、抬升成功率。**

## 实验设计（单变量消融口径）

| 臂 | 配置 | 唯一差异 | 输出 |
|----|------|----------|------|
| A | SFT 不做 RL | —（基线，2026-10-27 存档） | `outputs_sft_3m\eval\` |
| B | GRPO + 奖励 v1 | `reward_version: v1` | `exp_grpo_reward\orig\` |
| C | GRPO + 奖励 v2 | `reward_version: v2`（+够球进度分，封顶 +0.2） | `exp_grpo_reward\shaped\` |

- **冻结项（B/C 逐项相同）**：seed=42、SFT 起点（outputs_sft_3m/train/pocketvla-3m）、lr 2.5e-5、
  group_size 8、iterations 100、steps_per_domain 20、KL 2.0、aux 0.5、early_stop 20。
- **判据集**：`dataset\test.npz` 固定 500 场景（与训练场景不相交），三臂同一判据。
- **口径声明**：C vs B ＝"改奖励"单变量效果；B/C vs A ＝"上 RL"效果。两种口径分开陈述，不混称。

## 步骤 → 脚本 → 证据文件 → 结论

| 步骤 | 脚本/配置 | 证据文件 | 结论 |
|------|-----------|----------|------|
| 1. 代码改动 | `scripts\reward_patch.diff`（git diff 冻结副本） | 同左 | 改动仅 3 处：奖励 v2 分支、min_ee_dist 记账、配置开关 |
| 2. B 臂训练 | `grpo_orig.yaml`（副本见 `scripts\`） | `exp_grpo_reward\orig\grpo_log.json`、`grpo_curve.png` | 22 轮早停（best=第 2 轮，mean_reward 1.057）；总耗时 5468s |
| 3. C 臂训练 | `grpo_shaped.yaml`（副本见 `scripts\`） | `exp_grpo_reward\shaped\grpo_log.json`、`grpo_curve.png` | 31 轮早停（best=第 11 轮，mean_reward 1.209）；总耗时 7508s |
| 4. 终评（500 场景） | `pvla\evaluate.py`（仓库内） | 三臂 `eval_report.json`（A 在 `outputs_sft_3m\eval`） | A 68.8% / B 64.2% / C 66.6% |
| 5. 对比出图 | `scripts\make_compare_figs.py` | `fig1_成功率对比.png`、`fig2_失败归因对比.png`、`fig3_grpo训练曲线.png`、`compare_summary.json` | 已生成 |

## 结论（强度分级：铁证/中等/存疑）

| # | 结论 | 证据 | 强度 |
|---|------|------|------|
| 1 | **C vs B（改奖励单变量）：成功率 66.6% vs 64.2%（+2.4pp），"抓到没放进" 33→17 近乎减半** | fig1/fig2、compare_summary.json | **中等**（单 seed；分桶大挪移比总分更醒目） |
| 2 | **假设"够球进度分缩小 never_grasped 桶"被否决**：该桶 133(A)→139(B)→144(C) 不降反升 | fig2 | **中等（否定方向）**——被推翻的假设同样留档 |
| 3 | 改善的真实通道：v2 稳住了"放"阶段（v1 的 RL 把放置练毛糙：33 起），且有效训练窗口更长（best 第 11 轮 vs 第 2 轮） | grpo_log.json 两份 | 中等 |
| 4 | B < A（64.2 vs 68.8，−4.6pp）：**该配置下 GRPO 未超越 SFT 基线** | fig1 | 中等 |
| 5 | C < A（66.6 vs 68.8，−2.2pp） | fig1 | **存疑**（差值小于单 seed 噪声量级，不参与裁决） |
| 6 | 推测机制（**存疑，待验证**）：回合级标量奖励无法给"闭爪时机"归因；reach 分可能稀释正样本里"真抓到"的占比（grasp_rate 72.4→70.8→70.0 递减与此一致） | fig1、奖励代码 | 存疑 |

## 对简历/面试的可用口径（如实、不夸大）

- 「改进 GRPO 奖励函数（加够球进度塑形分），放置类失败 33→17、成功率 64.2%→66.6%（vs 默认奖励），单变量消融、固定判据 500 场景」——**对默认 GRPO 的改进成立（中等强度）**；
- 「同时发现 3M 模型/该任务下 GRPO 未超越 SFT 基线，定位到优势信号 2—11 轮即饱和、回合级奖励归因受限」——**坦诚的负结果，比"全都成功"更可信，也是面试深挖素材**。

## 已知弱点披露

1. **单 seed**：seed=42 单次运行，无多种子误差棒；组间差 <2% 不下结论（降级为存疑）。
2. **模型类对比缺失**：A 臂未重训，直接沿用 10-27 存档评测（同一 test.npz、同一评测代码，判据一致）。
3. 够球进度分的系数（0.2）与尺度（2×grasp_thresh）为手工设定，未做系数扫描。
4. 训练场景回报（grpo_log 的 mean_reward）两臂奖励函数不同，**绝对值不可横向比**，只比各自趋势；跨臂比的只有测试集成功率/失败归因。
