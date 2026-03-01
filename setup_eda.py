import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

text = """\
# Driver Drowsiness Detection - Exploratory Data Analysis
This notebook covers Phase 1: Data Understanding & Validation.
"""

code1 = """\
import os
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import numpy as np

raw_dir = '../data/raw'
classes = ['Open', 'Closed', 'yawn', 'no_yawn']

# 1. Dataset Audit (Counts)
counts = {}
for c in classes:
    path = os.path.join(raw_dir, c)
    if os.path.exists(path):
        counts[c] = len(os.listdir(path))
        
print("Class Counts:", counts)

plt.figure(figsize=(8, 5))
sns.barplot(x=list(counts.keys()), y=list(counts.values()), palette='viridis')
plt.title('Class Distribution')
plt.ylabel('Number of Images')
plt.show()
"""

code2 = """\
# 2. Visualize Sample Images
fig, axes = plt.subplots(4, 5, figsize=(15, 12))
for i, c in enumerate(classes):
    path = os.path.join(raw_dir, c)
    if not os.path.exists(path): continue
    samples = os.listdir(path)[:5]
    for j, img_name in enumerate(samples):
        img_path = os.path.join(path, img_name)
        img = Image.open(img_path)
        axes[i, j].imshow(img)
        axes[i, j].set_title(c)
        axes[i, j].axis('off')
        
plt.tight_layout()
plt.show()
"""

code3 = """\
# 3. Image Resolution & Intensity Check
widths, heights, intensities = [], [], []
for c in classes:
    path = os.path.join(raw_dir, c)
    if not os.path.exists(path): continue
    for img_name in os.listdir(path):
        img_path = os.path.join(path, img_name)
        try:
            with Image.open(img_path) as img:
                img = img.convert('RGB')
                w, h = img.size
                widths.append(w)
                heights.append(h)
                arr = np.array(img).flatten()
                # Sample pixels to avoid huge memory spike
                intensities.extend(np.random.choice(arr, size=100))
        except Exception as e:
            print(f"Error loading {img_path}: {e}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(widths, color='blue', alpha=0.5, label='Width', ax=ax1)
sns.histplot(heights, color='red', alpha=0.5, label='Height', ax=ax1)
ax1.set_title('Image Resolution Distribution')
ax1.legend()

sns.histplot(intensities, bins=50, color='purple', ax=ax2)
ax2.set_title('Pixel Intensity Histogram')

plt.show()
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(text),
    nbf.v4.new_code_cell(code1),
    nbf.v4.new_code_cell(code2),
    nbf.v4.new_code_cell(code3)
]

with open('notebooks/eda.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print("EDA Notebook successfully generated.")
