import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
os.makedirs("results/figures", exist_ok=True)

df = pd.read_csv("results/metrics.csv")

metrics_cols = [
    "train_time_s", "infer_time_s",
    "train_peak_ram_mb", "infer_peak_ram_mb",
    "train_energy_j", "infer_energy_j",
    "accuracy", "precision", "recall", "f1_score"
]

full_df = df[df["data_fraction"] == 1.0]
summary_rows = []
for model, grp in full_df.groupby("model"):
    row = {"Model": model}
    for col in metrics_cols:
        m, s = grp[col].mean(), grp[col].std()
        row[col] = f"{m:.4f} ± {s:.4f}"
    summary_rows.append(row)

summary_table = pd.DataFrame(summary_rows)
summary_table.to_csv("results/summary_100pct.csv", index=False)

# Grafik 1: Eğitim ve Tahmin Süresi Ölçeklenme Eğrileri
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for model, grp in df.groupby("model"):
    stats = grp.groupby("train_samples")["train_time_s"].agg(["mean", "std"]).reset_index()
    axes[0].errorbar(stats["train_samples"], stats["mean"], yerr=stats["std"], marker="o", capsize=3, label=model)
axes[0].set_title("Training Time vs. Dataset Size")
axes[0].set_xlabel("Training Samples")
axes[0].set_ylabel("Time (seconds)")
axes[0].legend()

for model, grp in df.groupby("model"):
    stats = grp.groupby("train_samples")["infer_time_s"].agg(["mean", "std"]).reset_index()
    axes[1].errorbar(stats["train_samples"], stats["mean"], yerr=stats["std"], marker="s", capsize=3, label=model)
axes[1].set_title("Inference Time vs. Dataset Size")
axes[1].set_xlabel("Training Samples")
axes[1].set_ylabel("Time (seconds)")
axes[1].legend()

plt.tight_layout()
plt.savefig("results/figures/fig1_time_scaling.png", dpi=300)
plt.close()

# Grafik 2: Peak RAM ve Enerji Ölçeklenme Eğrileri
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for model, grp in df.groupby("model"):
    stats = grp.groupby("train_samples")["train_peak_ram_mb"].agg(["mean", "std"]).reset_index()
    axes[0].errorbar(stats["train_samples"], stats["mean"], yerr=stats["std"], marker="o", capsize=3, label=model)
axes[0].set_title("Training Peak RAM vs. Dataset Size")
axes[0].set_xlabel("Training Samples")
axes[0].set_ylabel("Peak RAM (MB)")
axes[0].legend()

df["total_energy_j"] = df["train_energy_j"] + df["infer_energy_j"]
for model, grp in df.groupby("model"):
    stats = grp.groupby("train_samples")["total_energy_j"].agg(["mean", "std"]).reset_index()
    axes[1].errorbar(stats["train_samples"], stats["mean"], yerr=stats["std"], marker="^", capsize=3, label=model)
axes[1].set_title("Total Energy Consumption vs. Dataset Size")
axes[1].set_xlabel("Training Samples")
axes[1].set_ylabel("Energy (Joules)")
axes[1].legend()

plt.tight_layout()
plt.savefig("results/figures/fig2_memory_energy_scaling.png", dpi=300)
plt.close()

# Grafik 3: Performans (Accuracy & F1-Score) Ölçeklenme Eğrileri
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for model, grp in df.groupby("model"):
    stats = grp.groupby("train_samples")["accuracy"].agg(["mean", "std"]).reset_index()
    axes[0].errorbar(stats["train_samples"], stats["mean"], yerr=stats["std"], marker="o", capsize=3, label=model)
axes[0].set_title("Accuracy vs. Dataset Size")
axes[0].set_xlabel("Training Samples")
axes[0].set_ylabel("Accuracy")
axes[0].legend()

for model, grp in df.groupby("model"):
    stats = grp.groupby("train_samples")["f1_score"].agg(["mean", "std"]).reset_index()
    axes[1].errorbar(stats["train_samples"], stats["mean"], yerr=stats["std"], marker="s", capsize=3, label=model)
axes[1].set_title("Weighted F1-Score vs. Dataset Size")
axes[1].set_xlabel("Training Samples")
axes[1].set_ylabel("F1-Score")
axes[1].legend()

plt.tight_layout()
plt.savefig("results/figures/fig3_performance_scaling.png", dpi=300)
plt.close()

# Grafik 4: Time - Space - Energy - Performance Trade-off Analizi (%100 Veri)
full_means = full_df.groupby("model")[["train_time_s", "infer_time_s", "train_peak_ram_mb", "train_energy_j", "infer_energy_j", "f1_score"]].mean().reset_index()
full_means["total_energy_j"] = full_means["train_energy_j"] + full_means["infer_energy_j"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for _, r in full_means.iterrows():
    axes[0].scatter(r["total_energy_j"], r["f1_score"], s=max(r["train_peak_ram_mb"] * 40, 80), alpha=0.8, label=r["model"])
    axes[0].annotate(r["model"], (r["total_energy_j"], r["f1_score"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
axes[0].set_title("Performance vs. Total Energy Trade-off (100% Data)")
axes[0].set_xlabel("Total Energy (Joules)")
axes[0].set_ylabel("Weighted F1-Score")

x = np.arange(len(full_means))
w = 0.35
axes[1].bar(x - w/2, full_means["train_time_s"], width=w, label="Training Time")
axes[1].bar(x + w/2, full_means["infer_time_s"], width=w, label="Inference Time")
axes[1].set_xticks(x)
axes[1].set_xticklabels(full_means["model"], rotation=20, ha="right")
axes[1].set_title("Training vs. Inference Time (100% Data)")
axes[1].set_ylabel("Time (seconds)")
axes[1].legend()

plt.tight_layout()
plt.savefig("results/figures/fig4_tradeoff_analysis.png", dpi=300)
plt.close()