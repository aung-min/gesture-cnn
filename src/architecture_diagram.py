import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Arrow


fig, ax = plt.subplots(figsize=(10, 3))
ax.axis('off')


# Helper function for blocks
def block(x, y, w, h, text, color='#f2f2f2'):
    rect = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02',
    ec='black', fc=color, lw=1.2)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=9)


# Define positions
x0, y0 = 0, 0


# Input
block(x0, y0, 0.7, 1.2, 'Input\n64×64×1')
ax.arrow(0.7, 0.6, 0.3, 0, head_width=0.1, head_length=0.1, fc='k', ec='k')


# Conv1
block(1.2, y0, 1.0, 1.2, 'Conv1\n3×3×32\nReLU\nMaxPool(2×2)')
ax.arrow(2.2, 0.6, 0.3, 0, head_width=0.1, head_length=0.1, fc='k', ec='k')


# Conv2
block(2.7, y0, 1.0, 1.2, 'Conv2\n3×3×64\nReLU\nMaxPool(2×2)')
ax.arrow(3.7, 0.6, 0.3, 0, head_width=0.1, head_length=0.1, fc='k', ec='k')


# Conv3
block(4.2, y0, 1.0, 1.2, 'Conv3\n3×3×96\nReLU\nMaxPool(2×2)')
ax.arrow(5.2, 0.6, 0.3, 0, head_width=0.1, head_length=0.1, fc='k', ec='k')


# Flatten
block(5.7, y0, 0.9, 1.2, 'Flatten\n8192')
ax.arrow(6.6, 0.6, 0.3, 0, head_width=0.1, head_length=0.1, fc='k', ec='k')


# Dense1
block(7.1, y0, 1.0, 1.2, 'Dense1\n128 units\nReLU\nDropout(0.5)')
ax.arrow(8.1, 0.6, 0.3, 0, head_width=0.1, head_length=0.1, fc='k', ec='k')


# Dense2
block(8.6, y0, 0.8, 1.2, 'Dense2\n10 units\nSoftmax')


# Title
ax.text(0, 1.5, 'Proposed Three-Layer CNN Architecture', fontsize=11, fontweight='bold')


plt.xlim(-0.5, 10)
plt.ylim(-0.5, 2)
plt.tight_layout()
plt.show()