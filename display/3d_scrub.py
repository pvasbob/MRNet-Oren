import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# 1. Load your MRNet data
data = np.load('MRNet-v1.0/valid/axial/1130.npy')
num_slices = data.shape[0]

fig, ax = plt.subplots(figsize=(6, 7))
plt.subplots_adjust(bottom=0.15)

# Initial slice index
idx = num_slices // 2
img = ax.imshow(data[idx], cmap='gray')
ax.set_title(f"Slice {idx} / {num_slices-1}")
ax.axis('off')

# 2. Setup the Slider
ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03])
slider = Slider(ax_slider, 'Slice', 0, num_slices - 1, valinit=idx, valfmt='%0.0f')

def update(val):
    new_idx = int(slider.val)
    img.set_data(data[new_idx])
    ax.set_title(f"Slice {new_idx} / {num_slices-1}")
    fig.canvas.draw_idle()

slider.on_changed(update)

# 3. Add Keyboard Navigation (Left/Right arrows)
def on_key(event):
    current_val = slider.val
    if event.key == 'right' or event.key == 'up':
        slider.set_val(min(current_val + 1, num_slices - 1))
    elif event.key == 'left' or event.key == 'down':
        slider.set_val(max(current_val - 1, 0))

fig.canvas.mpl_connect('key_press_event', on_key)

print("Use the slider or arrow keys to navigate slices.")
plt.show()