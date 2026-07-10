import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# Global Font Settings (All Bold)
# ==========================================
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11

# ==========================================
# Figure 1: Performance Comparison
# ==========================================
metrics = [
    'Accuracy',
    'Precision',
    'Recall',
    'F1 Score',
    'Specificity',
    'Detection Time'
]

proposed = [98, 97, 98, 97, 95, 85]
mrsgotl = [95, 94, 96, 95, 92, 93]
hybrid_mamba = [93, 92, 94, 93, 90, 99]

x = np.arange(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 6))

bars1 = ax.bar(x - width, proposed, width,
               label='Proposed',
               edgecolor='black')

bars2 = ax.bar(x, mrsgotl, width,
               label='MRSGOTL',
               edgecolor='black')

bars3 = ax.bar(x + width, hybrid_mamba, width,
               label='Existing Hybrid Mamba Model [1]',
               edgecolor='black')

ax.set_xlabel('Metrics', fontsize=14, fontweight='bold')
ax.set_ylabel('Value', fontsize=14, fontweight='bold')
ax.set_title('Comparison of Neuropathic Pain Detection Performance',
             fontsize=16,
             fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(metrics, rotation=15, fontweight='bold')

# Make Y-axis labels bold
for label in ax.get_yticklabels():
    label.set_fontweight('bold')

ax.grid(axis='y', linestyle='--', alpha=0.5)

# Legend below figure and bold
legend = ax.legend(
    loc='upper center',
    bbox_to_anchor=(0.5, -0.18),
    ncol=3,
    frameon=True,
    prop={'weight': 'bold', 'size': 11}
)

plt.tight_layout()

# Save Figure 1
plt.savefig(
    'Performance_Comparison.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


# ==========================================
# Figure 2: Error Rate Comparison
# ==========================================
models = [
    'Proposed',
    'MRSGOTL',
    'Hybrid Mamba'
]

error_rate = [2, 5, 7]

fig, ax = plt.subplots(figsize=(8, 6))

bars = ax.bar(
    models,
    error_rate,
    edgecolor='black'
)

ax.set_xlabel('Models', fontsize=14, fontweight='bold')
ax.set_ylabel('Error Rate (%)', fontsize=14, fontweight='bold')
ax.set_title('Error Rate Comparison',
             fontsize=16,
             fontweight='bold')

# Make tick labels bold
for label in ax.get_xticklabels():
    label.set_fontweight('bold')

for label in ax.get_yticklabels():
    label.set_fontweight('bold')

ax.grid(axis='y', linestyle='--', alpha=0.5)

# Value labels
for bar in bars:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width()/2,
        height + 0.1,
        f'{height}%',
        ha='center',
        va='bottom',
        fontsize=11,
        fontweight='bold'
    )

# Legend below figure and bold
legend = ax.legend(
    ['Error Rate'],
    loc='upper center',
    bbox_to_anchor=(0.5, -0.15),
    frameon=True,
    prop={'weight': 'bold', 'size': 11}
)

plt.tight_layout()

# Save Figure 2
plt.savefig(
    'Error_Rate_Comparison.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()