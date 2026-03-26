import matplotlib.pyplot as plt
import matplotlib.patches as patches

fig, ax = plt.subplots(figsize=(10, 6))

# Draw the input
input_rect = patches.FancyBboxPatch((0.1, 0.8), 0.1, 0.1, boxstyle="round,pad=0.1", edgecolor='black', facecolor='lightblue')
ax.add_patch(input_rect)
ax.text(0.15, 0.85, "Input", ha='center', va='center')

# Draw the linear projections for Q, K, V for each head
head_count = 4  # Number of heads
for i in range(head_count):
    y_offset = 0.6 - i * 0.15
    q_rect = patches.FancyBboxPatch((0.3, y_offset), 0.1, 0.1, boxstyle="round,pad=0.1", edgecolor='black', facecolor='lightgreen')
    k_rect = patches.FancyBboxPatch((0.45, y_offset), 0.1, 0.1, boxstyle="round,pad=0.1", edgecolor='black', facecolor='lightgreen')
    v_rect = patches.FancyBboxPatch((0.6, y_offset), 0.1, 0.1, boxstyle="round,pad=0.1", edgecolor='black', facecolor='lightgreen')
    ax.add_patch(q_rect)
    ax.add_patch(k_rect)
    ax.add_patch(v_rect)
    ax.text(0.35, y_offset + 0.05, f"Q{i+1}", ha='center', va='center')
    ax.text(0.5, y_offset + 0.05, f"K{i+1}", ha='center', va='center')
    ax.text(0.65, y_offset + 0.05, f"V{i+1}", ha='center', va='center')

# Draw arrows from input to each head's Q, K, V
arrow_props = dict(facecolor='black', edgecolor='black', arrowstyle='->')
for i in range(head_count):
    y_offset = 0.6 - i * 0.15 + 0.05
    ax.annotate('', xy=(0.3, y_offset), xytext=(0.2, 0.85), arrowprops=arrow_props)
    ax.annotate('', xy=(0.45, y_offset), xytext=(0.2, 0.85), arrowprops=arrow_props)
    ax.annotate('', xy=(0.6, y_offset), xytext=(0.2, 0.85), arrowprops=arrow_props)

# Draw the self-attention output for each head
for i in range(head_count):
    y_offset = 0.6 - i * 0.15
    sa_rect = patches.FancyBboxPatch((0.75, y_offset), 0.1, 0.1, boxstyle="round,pad=0.1", edgecolor='black', facecolor='orange')
    ax.add_patch(sa_rect)
    ax.text(0.8, y_offset + 0.05, f"Head{i+1}", ha='center', va='center')

# Draw arrows from Q, K, V to self-attention output for each head
for i in range(head_count):
    y_offset = 0.6 - i * 0.15 + 0.05
    ax.annotate('', xy=(0.75, y_offset), xytext=(0.35, y_offset), arrowprops=arrow_props)
    ax.annotate('', xy=(0.75, y_offset), xytext=(0.5, y_offset), arrowprops=arrow_props)
    ax.annotate('', xy=(0.75, y_offset), xytext=(0.65, y_offset), arrowprops=arrow_props)

# Draw the concatenation of heads
concat_rect = patches.FancyBboxPatch((0.9, 0.4), 0.1, 0.5, boxstyle="round,pad=0.1", edgecolor='black', facecolor='lightblue')
ax.add_patch(concat_rect)
ax.text(0.95, 0.65, "Concat", ha='center', va='center', rotation=90)

# Draw arrows from self-attention outputs to concatenation
for i in range(head_count):
    y_offset = 0.6 - i * 0.15 + 0.05
    ax.annotate('', xy=(0.9, 0.65), xytext=(0.85, y_offset), arrowprops=arrow_props)

# Draw the final linear projection
output_rect = patches.FancyBboxPatch((1.1, 0.6), 0.1, 0.1, boxstyle="round,pad=0.1", edgecolor='black', facecolor='lightblue')
ax.add_patch(output_rect)
ax.text(1.15, 0.65, "Output", ha='center', va='center')

# Draw arrow from concatenation to final output
ax.annotate('', xy=(1.1, 0.65), xytext=(1.0, 0.65), arrowprops=arrow_props)

ax.set_xlim(0, 1.3)
ax.set_ylim(0.3, 1)
ax.axis('off')
plt.show()
