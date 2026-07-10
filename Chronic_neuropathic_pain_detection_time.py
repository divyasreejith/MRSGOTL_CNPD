import numpy as np
import matplotlib.pyplot as plt


data = np.loadtxt('Performance/DT.txt')


signals = data[:, 0]
proposed = data[:, 1]
mrsgotl = data[:, 2]
bfn = data[:, 3]


x = np.arange(len(signals))
width = 0.25


plt.figure(figsize=(12, 8))

color1 = '#1f77b4'   
color2 = '#ff7f0e'   
color3 = '#2ca02c'  

plt.bar(x - width, proposed, width, label='Proposed MRSGOTL', color=color1)
plt.bar(x, mrsgotl, width, label='Existing  Hybrid Mamba Model  [1]', color=color2)
plt.bar(x + width, bfn, width, label='Existing  BFN approach', color=color3)

plt.xlabel('Number of EEG Signals', fontsize=14, fontweight='bold')
plt.ylabel('Chronic neuropathic pain detection time  (sec)  ', fontsize=14, fontweight='bold')
plt.xticks(x, signals.astype(int), fontweight='bold', fontsize=12)
plt.yticks(fontweight='bold', fontsize=12)

legend = plt.legend(loc='upper center',
                    bbox_to_anchor=(0.5, -0.15),
                    prop={'size':"14"},
                    ncol=3,
                    frameon=False)

for text in legend.get_texts():
    text.set_fontweight('bold')

plt.tight_layout()

plt.savefig('Chronic neuropathic pain detection time_bar_chart.png', dpi=300, bbox_inches='tight')

plt.show()