# download datasets from mnist mirror

import subprocess

base = "https://storage.googleapis.com/cvdf-datasets/mnist/"
files = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]

for f in files:
    subprocess.run(["curl", "-fLO", base + f], check=True)
