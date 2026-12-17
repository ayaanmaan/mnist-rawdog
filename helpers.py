import numpy as np

def linear_forward(X, W, b):
    Z = X @ W + b
    cache = (X, W)
    return Z, cache

def relu_forward(Z):
    return np.maximum(0.0, Z), (Z,)

def cross_entropy_forward(logits, y):
    logits_shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits_shifted)
    sum_exp = np.sum(exp_logits, axis=1, keepdims=True)

    p = exp_logits / sum_exp
    log_p = logits_shifted - np.log(sum_exp)
    loss = -np.mean(log_p[np.arange(y.shape[0]), y])

    cache = (p, y)
    return loss, cache

def cross_entropy_backward(cache):
    p, y = cache
    N = y.shape[0]

    dlogits = p.copy()
    dlogits[np.arange(N), y] -= 1
    dlogits /= N

    return dlogits

def relu_backward(dH, cache):
    return np.where(cache[0] > 0, dH, 0)

def linear_backward(dZ, cache):
    X, W = cache
    dW = X.T @ dZ
    db = np.sum(dZ, axis=0, keepdims=False)
    dX = dZ @ W.T
    return (dX, dW, db)

def hidden_layer(X, W, b):
    Z, cache = linear_forward(X, W, b)
    H = relu_forward(Z)[0]
    return Z, H

def loss(X, y, W, b):

    Z1, H = hidden_layer(X, W[0], b[0])
    Z2, cache3 = linear_forward(H, W[1], b[1])
    loss, cache4 = cross_entropy_forward(Z2, y)
    p = cache4[0]
    return loss

# def net_backward(dlogits, caches):