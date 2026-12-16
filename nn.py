import idxread

X_train = idxread.dataset_read("train-images-idx3-ubyte.gz")
y_train = idxread.dataset_read("train-labels-idx1-ubyte.gz")

X_test = idxread.dataset_read("t10k-images-idx3-ubyte.gz")
y_test = idxread.dataset_read("t10k-labels-idx1-ubyte.gz")

# idxread.plot_viz(X_train, y_train)
# idxread.plot_viz(X_test, y_test)

