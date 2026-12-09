from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# SETTINGS
# ============================================================

BASE_DIR = Path(
    "/u/izahan/reasoning_proj/results_adaptive/summary_results"
)

FIGURE_DIR = BASE_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD SUMMARY FILES
# ============================================================

overall = pd.read_csv(
    BASE_DIR / "overall_summary.csv"
)

level = pd.read_csv(
    BASE_DIR / "level_summary.csv"
)

accuracy_comparison = pd.read_csv(
    BASE_DIR / "accuracy_comparison.csv"
)

subject = pd.read_csv(
    BASE_DIR / "subject_summary.csv"
)

questions = pd.read_csv(
    BASE_DIR / "per_question_results.csv"
)


print("\n" + "=" * 80)
print("FILES LOADED SUCCESSFULLY")
print("=" * 80)

print(f"Questions: {len(questions)}")

levels_sorted = sorted(
    questions["level"].dropna().unique()
)

print(f"Levels: {levels_sorted}")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def save_figure(filename):
    """
    Save current matplotlib figure as a high-resolution PNG.
    """

    output_path = FIGURE_DIR / filename

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {output_path}")


def get_metric(metric_name):
    """
    Read one metric from overall_summary.csv.
    """

    result = overall.loc[
        overall["Metric"] == metric_name,
        "Value"
    ]

    if result.empty:
        return np.nan

    return float(result.iloc[0])


# ============================================================
# FIGURE 1
# ACCURACY: THINK VS NO-THINK BY LEVEL
# ============================================================

x = np.arange(len(level))
width = 0.35

plt.figure(figsize=(9, 6))

plt.bar(
    x - width / 2,
    level["No-Think Accuracy (%)"],
    width,
    label="No-Think"
)

plt.bar(
    x + width / 2,
    level["Think Accuracy (%)"],
    width,
    label="Think"
)

plt.xticks(
    x,
    level["Level"]
)

plt.xlabel("Question Complexity Level")
plt.ylabel("Accuracy (%)")

plt.title(
    "Accuracy by Question Complexity Level"
)

plt.ylim(0, 100)

plt.legend()

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "01_accuracy_by_level.png"
)


# ============================================================
# FIGURE 2
# ACCURACY GAIN FROM THINKING BY LEVEL
# ============================================================

plt.figure(figsize=(8, 5))

plt.bar(
    level["Level"],
    level["Accuracy Gain (pp)"]
)

plt.axhline(
    y=0,
    linewidth=1
)

plt.xlabel("Question Complexity Level")

plt.ylabel(
    "Accuracy Gain (Percentage Points)"
)

plt.title(
    "Accuracy Improvement from Thinking by Complexity"
)

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "02_accuracy_gain_by_level.png"
)


# ============================================================
# FIGURE 3
# THINK VS NO-THINK TOKEN COST BY LEVEL
# ============================================================

x = np.arange(len(level))

plt.figure(figsize=(9, 6))

plt.bar(
    x - width / 2,
    level["Avg No-Think Tokens"],
    width,
    label="No-Think"
)

plt.bar(
    x + width / 2,
    level["Avg Think Tokens"],
    width,
    label="Think"
)

plt.xticks(
    x,
    level["Level"]
)

plt.xlabel("Question Complexity Level")
plt.ylabel("Average Generation Tokens")

plt.title(
    "Token Cost by Question Complexity"
)

plt.legend()

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "03_tokens_think_vs_no_think_by_level.png"
)


# ============================================================
# FIGURE 4
# ADDITIONAL TOKEN COST OF THINKING
# ============================================================

plt.figure(figsize=(8, 5))

plt.bar(
    level["Level"],
    level["Avg Additional Think Cost"]
)

plt.xlabel("Question Complexity Level")
plt.ylabel("Average Additional Tokens")

plt.title(
    "Additional Token Cost of Thinking by Complexity"
)

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "04_additional_token_cost_by_level.png"
)


# ============================================================
# FIGURE 5
# PURE THINKING TOKENS BY LEVEL
# ============================================================

plt.figure(figsize=(8, 5))

plt.bar(
    level["Level"],
    level["Avg Pure Thinking Tokens"]
)

plt.xlabel("Question Complexity Level")
plt.ylabel("Average Thinking Tokens")

plt.title(
    "Pure Thinking Tokens by Question Complexity"
)

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "05_pure_thinking_tokens_by_level.png"
)


# ============================================================
# FIGURE 6
# ANSWER TOKENS BY LEVEL
# ============================================================

x = np.arange(len(level))

plt.figure(figsize=(9, 6))

plt.bar(
    x - width / 2,
    level["Avg No-Think Answer Tokens"],
    width,
    label="No-Think"
)

plt.bar(
    x + width / 2,
    level["Avg Think Answer Tokens"],
    width,
    label="Think"
)

plt.xticks(
    x,
    level["Level"]
)

plt.xlabel("Question Complexity Level")
plt.ylabel("Average Answer Tokens")

plt.title(
    "Answer Length by Question Complexity"
)

plt.legend()

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "06_answer_tokens_by_level.png"
)


# ============================================================
# FIGURE 7
# LATENCY BY LEVEL
# ============================================================

x = np.arange(len(level))

plt.figure(figsize=(9, 6))

plt.bar(
    x - width / 2,
    level["Avg No-Think Latency (s)"],
    width,
    label="No-Think"
)

plt.bar(
    x + width / 2,
    level["Avg Think Latency (s)"],
    width,
    label="Think"
)

plt.xticks(
    x,
    level["Level"]
)

plt.xlabel("Question Complexity Level")
plt.ylabel("Average Latency (seconds)")

plt.title(
    "Latency by Question Complexity"
)

plt.legend()

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "07_latency_by_level.png"
)


# ============================================================
# FIGURE 8
# ADDITIONAL LATENCY FROM THINKING
# ============================================================

plt.figure(figsize=(8, 5))

plt.bar(
    level["Level"],
    level["Avg Additional Latency (s)"]
)

plt.xlabel("Question Complexity Level")
plt.ylabel("Additional Latency (seconds)")

plt.title(
    "Additional Latency from Thinking"
)

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "08_additional_latency_by_level.png"
)


# ============================================================
# FIGURE 9
# OVERALL ACCURACY
# ============================================================

overall_no_think_accuracy = get_metric(
    "No-think accuracy (%)"
)

overall_think_accuracy = get_metric(
    "Think accuracy (%)"
)

plt.figure(figsize=(7, 5))

plt.bar(
    ["No-Think", "Think"],
    [
        overall_no_think_accuracy,
        overall_think_accuracy
    ]
)

plt.ylabel("Accuracy (%)")

plt.title(
    "Overall Accuracy: Think vs No-Think"
)

plt.ylim(0, 100)

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "09_overall_accuracy.png"
)


# ============================================================
# FIGURE 10
# OVERALL TOKEN COST
# ============================================================

overall_no_think_tokens = get_metric(
    "Average no-think tokens"
)

overall_think_tokens = get_metric(
    "Average think tokens"
)

plt.figure(figsize=(7, 5))

plt.bar(
    ["No-Think", "Think"],
    [
        overall_no_think_tokens,
        overall_think_tokens
    ]
)

plt.ylabel("Average Generation Tokens")

plt.title(
    "Overall Token Cost: Think vs No-Think"
)

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "10_overall_token_cost.png"
)


# ============================================================
# FIGURE 11
# WHEN THINKING HELPED / HURT
# ============================================================

plt.figure(figsize=(9, 5))

plt.bar(
    accuracy_comparison["Result"],
    accuracy_comparison["Questions"]
)

plt.ylabel("Number of Questions")

plt.title(
    "Effect of Thinking on Answer Correctness"
)

plt.xticks(
    rotation=15,
    ha="right"
)

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "11_thinking_helped_hurt.png"
)


# ============================================================
# FIGURE 12
# PER-QUESTION ADDITIONAL TOKEN COST BY LEVEL
# ============================================================

rng = np.random.default_rng(42)

jitter = rng.normal(
    loc=0,
    scale=0.05,
    size=len(questions)
)

plt.figure(figsize=(9, 6))

plt.scatter(
    questions["level"] + jitter,
    questions["additional_think_tokens"],
    alpha=0.45
)

plt.xlabel("Question Complexity Level")

plt.ylabel(
    "Additional Thinking-Mode Tokens"
)

plt.title(
    "Per-Question Additional Token Cost by Complexity"
)

plt.xticks(
    levels_sorted
)

plt.grid(
    alpha=0.25
)

save_figure(
    "12_per_question_additional_tokens.png"
)


# ============================================================
# FIGURE 13
# THINKING TOKEN DISTRIBUTION BY LEVEL
# ============================================================

thinking_data = []

for level_value in levels_sorted:

    level_tokens = questions.loc[
        questions["level"] == level_value,
        "pure_thinking_tokens"
    ].dropna()

    thinking_data.append(
        level_tokens.values
    )


plt.figure(figsize=(9, 6))

plt.boxplot(
    thinking_data,
    tick_labels=levels_sorted,
    showfliers=False
)

plt.xlabel("Question Complexity Level")
plt.ylabel("Pure Thinking Tokens")

plt.title(
    "Distribution of Thinking Tokens by Complexity"
)

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "13_thinking_token_distribution_by_level.png"
)


# ============================================================
# FIGURE 14
# TOKEN COST VS ACCURACY EFFECT
# ============================================================

groups = {

    "Thinking helped": (
        (questions["no_think_correct"] == 0)
        &
        (questions["think_correct"] == 1)
    ),

    "Thinking hurt": (
        (questions["no_think_correct"] == 1)
        &
        (questions["think_correct"] == 0)
    ),

    "No accuracy change": (
        questions["no_think_correct"]
        ==
        questions["think_correct"]
    )
}


box_data = []
box_labels = []


for label_name, mask in groups.items():

    values = questions.loc[
        mask,
        "additional_think_tokens"
    ].dropna()

    if not values.empty:

        box_data.append(
            values.values
        )

        box_labels.append(
            label_name
        )


plt.figure(figsize=(9, 6))


if box_data:

    plt.boxplot(
        box_data,
        tick_labels=box_labels,
        showfliers=False
    )


plt.ylabel(
    "Additional Thinking-Mode Tokens"
)

plt.title(
    "Additional Token Cost vs Accuracy Effect"
)

plt.xticks(
    rotation=10
)

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "14_token_cost_vs_accuracy_effect.png"
)


# ============================================================
# FIGURE 15
# COST FOR CORRECT VS INCORRECT THINK RESPONSES
# ============================================================

correct_cost = questions.loc[
    questions["think_correct"] == 1,
    "additional_think_tokens"
].mean()


incorrect_cost = questions.loc[
    questions["think_correct"] == 0,
    "additional_think_tokens"
].mean()


plt.figure(figsize=(7, 5))

plt.bar(
    [
        "Think Correct",
        "Think Incorrect"
    ],
    [
        correct_cost,
        incorrect_cost
    ]
)

plt.ylabel("Average Additional Tokens")

plt.title(
    "Thinking Cost for Correct vs Incorrect Answers"
)

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "15_thinking_cost_correct_vs_incorrect.png"
)


# ============================================================
# FIGURE 16
# NUMBER OF QUESTIONS BY LEVEL
# ============================================================

level_counts = (
    questions["level"]
    .value_counts()
    .sort_index()
)


plt.figure(figsize=(8, 5))

plt.bar(
    level_counts.index,
    level_counts.values
)

plt.xlabel("Question Complexity Level")
plt.ylabel("Number of Questions")

plt.title(
    "Number of Questions by Complexity Level"
)

plt.xticks(
    level_counts.index
)

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "16_question_count_by_level.png"
)


# ============================================================
# FIGURE 17
# ACCURACY GAIN PER 1000 ADDITIONAL TOKENS
# ============================================================

efficiency = level.copy()


efficiency["Gain per 1000 Tokens"] = np.where(

    efficiency["Avg Additional Think Cost"] != 0,

    (
        efficiency["Accuracy Gain (pp)"]
        /
        efficiency["Avg Additional Think Cost"]
        * 1000
    ),

    np.nan
)


plt.figure(figsize=(8, 5))

plt.bar(
    efficiency["Level"],
    efficiency["Gain per 1000 Tokens"]
)

plt.axhline(
    y=0,
    linewidth=1
)

plt.xlabel("Question Complexity Level")

plt.ylabel(
    "Accuracy Gain per 1,000 Additional Tokens"
)

plt.title(
    "Accuracy-Token Efficiency of Thinking"
)

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "17_accuracy_gain_per_1000_tokens.png"
)


# ============================================================
# FIGURE 18
# SUBJECT-WISE ACCURACY
# ============================================================

subject_plot = subject.sort_values(
    "questions",
    ascending=False
).copy()


if not subject_plot.empty:

    x_subject = np.arange(
        len(subject_plot)
    )

    subject_width = 0.38

    figure_height = max(
        6,
        len(subject_plot) * 0.45
    )

    plt.figure(
        figsize=(12, figure_height)
    )

    plt.barh(
        x_subject - subject_width / 2,
        subject_plot["no_think_accuracy"],
        height=subject_width,
        label="No-Think"
    )

    plt.barh(
        x_subject + subject_width / 2,
        subject_plot["think_accuracy"],
        height=subject_width,
        label="Think"
    )

    plt.yticks(
        x_subject,
        subject_plot["subject"]
    )

    plt.xlabel("Accuracy (%)")
    plt.ylabel("Subject")

    plt.title(
        "Accuracy by Subject"
    )

    plt.xlim(0, 100)

    plt.legend()

    plt.grid(
        axis="x",
        alpha=0.25
    )

    save_figure(
        "18_accuracy_by_subject.png"
    )


# ============================================================
# FIGURE 19
# SUBJECT-WISE ADDITIONAL THINKING COST
# ============================================================

if not subject_plot.empty:

    subject_cost = subject_plot.sort_values(
        "avg_additional_tokens"
    )

    figure_height = max(
        6,
        len(subject_cost) * 0.45
    )

    plt.figure(
        figsize=(10, figure_height)
    )

    plt.barh(
        subject_cost["subject"],
        subject_cost["avg_additional_tokens"]
    )

    plt.xlabel(
        "Average Additional Tokens"
    )

    plt.ylabel("Subject")

    plt.title(
        "Additional Thinking Cost by Subject"
    )

    plt.grid(
        axis="x",
        alpha=0.25
    )

    save_figure(
        "19_additional_tokens_by_subject.png"
    )


# ============================================================
# FIGURE 20
# COMBINED MAIN RESULTS
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 10)
)

x = np.arange(len(level))


# ------------------------------------------------------------
# PANEL A
# ACCURACY
# ------------------------------------------------------------

axes[0, 0].bar(
    x - width / 2,
    level["No-Think Accuracy (%)"],
    width,
    label="No-Think"
)

axes[0, 0].bar(
    x + width / 2,
    level["Think Accuracy (%)"],
    width,
    label="Think"
)

axes[0, 0].set_xticks(
    x
)

axes[0, 0].set_xticklabels(
    level["Level"]
)

axes[0, 0].set_ylim(
    0,
    100
)

axes[0, 0].set_xlabel(
    "Complexity Level"
)

axes[0, 0].set_ylabel(
    "Accuracy (%)"
)

axes[0, 0].set_title(
    "A. Accuracy"
)

axes[0, 0].legend()

axes[0, 0].grid(
    axis="y",
    alpha=0.25
)


# ------------------------------------------------------------
# PANEL B
# TOKEN COST
# ------------------------------------------------------------

axes[0, 1].bar(
    x - width / 2,
    level["Avg No-Think Tokens"],
    width,
    label="No-Think"
)

axes[0, 1].bar(
    x + width / 2,
    level["Avg Think Tokens"],
    width,
    label="Think"
)

axes[0, 1].set_xticks(
    x
)

axes[0, 1].set_xticklabels(
    level["Level"]
)

axes[0, 1].set_xlabel(
    "Complexity Level"
)

axes[0, 1].set_ylabel(
    "Average Tokens"
)

axes[0, 1].set_title(
    "B. Token Cost"
)

axes[0, 1].legend()

axes[0, 1].grid(
    axis="y",
    alpha=0.25
)


# ------------------------------------------------------------
# PANEL C
# ADDITIONAL THINKING COST
# ------------------------------------------------------------

axes[1, 0].bar(
    level["Level"],
    level["Avg Additional Think Cost"]
)

axes[1, 0].set_xlabel(
    "Complexity Level"
)

axes[1, 0].set_ylabel(
    "Additional Tokens"
)

axes[1, 0].set_title(
    "C. Additional Thinking Cost"
)

axes[1, 0].grid(
    axis="y",
    alpha=0.25
)


# ------------------------------------------------------------
# PANEL D
# LATENCY
# ------------------------------------------------------------

axes[1, 1].bar(
    x - width / 2,
    level["Avg No-Think Latency (s)"],
    width,
    label="No-Think"
)

axes[1, 1].bar(
    x + width / 2,
    level["Avg Think Latency (s)"],
    width,
    label="Think"
)

axes[1, 1].set_xticks(
    x
)

axes[1, 1].set_xticklabels(
    level["Level"]
)

axes[1, 1].set_xlabel(
    "Complexity Level"
)

axes[1, 1].set_ylabel(
    "Latency (seconds)"
)

axes[1, 1].set_title(
    "D. Latency"
)

axes[1, 1].legend()

axes[1, 1].grid(
    axis="y",
    alpha=0.25
)


fig.suptitle(
    "Think vs No-Think: Accuracy, Token Cost, and Latency",
    fontsize=16
)

plt.tight_layout(
    rect=[0, 0, 1, 0.96]
)


main_figure_path = (
    FIGURE_DIR
    / "20_main_results_combined.png"
)


plt.savefig(
    main_figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print(
    f"Saved: {main_figure_path}"
)


# ============================================================
# FINISHED
# ============================================================

print("\n" + "=" * 80)
print("ALL FIGURES GENERATED SUCCESSFULLY")
print("=" * 80)

print(
    f"\nFigure directory:\n{FIGURE_DIR}"
)

print("\nGenerated figures:")


for figure_file in sorted(
    FIGURE_DIR.glob("*.png")
):

    print(
        f"  {figure_file.name}"
    )


print(
    f"\nTotal figures: "
    f"{len(list(FIGURE_DIR.glob('*.png')))}"
)

print("\nDone.")