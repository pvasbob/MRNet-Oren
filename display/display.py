import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

print(f"Current Working Directory: {Path.cwd()}")

# Load the data - shape is (25, 256, 256)
data = np.load('MRNet-v1.0/valid/axial/1130.npy')

print(f"Data shape: {data.shape}")

# Select a specific slice (e.g., the 12th slice)
slice_index = 12 
plt.figure(figsize=(6, 6))

# data[slice_index] gives you a (256, 256) 2D array
plt.imshow(data[slice_index], cmap='gray')

plt.title(f"Slice {slice_index}")
plt.axis('off')
plt.show()

print('window closed')