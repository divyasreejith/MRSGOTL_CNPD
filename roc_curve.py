import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import auc


data = np.loadtxt('Performance/ROC.txt')


fpr = data[:, 0]
proposed = data[:, 1]
mamba = data[:, 2]
bfn = data[:, 3]


auc_proposed = auc(fpr, proposed)
auc_mamba = auc(fpr, mamba)
auc_bfn = auc(fpr, bfn)


plt.figure(figsize=(8, 6))


color1 = '#8e44ad'  
color2 = '#16a085'   
color3 = '#e74c3c'   


plt.plot(fpr, proposed, color=color1, linewidth=2.5,
         marker='o', markersize=8,
         label=f'Proposed MRSGOTL (AUC = {auc_proposed:.3f})')

plt.plot(fpr, mamba, color=color2, linewidth=2.5,
         marker='s', markersize=8,
         label=f'Existing  Hybrid Mamba Model  [1] (AUC = {auc_mamba:.3f})')

plt.plot(fpr, bfn, color=color3, linewidth=2.5,
         marker='^', markersize=8,
         label=f'Existing  BFN approach (AUC = {auc_bfn:.3f})')


plt.plot([0, 1], [0, 1], linestyle='--', linewidth=1.5, color='gray')


plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
plt.title('ROC Curve', fontsize=14, fontweight='bold')


plt.xticks(fontweight='bold')
plt.yticks(fontweight='bold')

legend = plt.legend(loc='upper center',
                    bbox_to_anchor=(0.5, -0.2),
                    ncol=1,
                    frameon=False)

for text in legend.get_texts():
    text.set_fontweight('bold')

plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
plt.show()