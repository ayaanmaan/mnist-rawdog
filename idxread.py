# read and visualise mnist datasets

import gzip
import numpy as np
import matplotlib.pyplot as plt

def dataset_read(datapath: str):
    with gzip.open(datapath, "rb") as f:
        f.read(3) # first two bytes are 0, third one is the payload dtype (uint8)
        ndim = int.from_bytes(f.read(1))
        buf = f.read(4*ndim)
        shape = tuple(np.frombuffer(buf, dtype=">u4").tolist()) # idx file is big-endian, np.uint32 uses native little-endianness which is why it gives wrong shape
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)
    return data

def plot_viz(images, labels, rows, cols):
    # dataset image subplots
    fig, axes = plt.subplots(rows, cols, figsize=(3, 3), squeeze=False)
    for i, ax in enumerate(axes.flat):
        sample = images[i]
        ax.imshow(sample, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"Sample {i} : {labels[i]}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()