def weighted_integral_mse(yhat, y, mask, w):
    """
    Approximates mean integrated squared error over the batch:
      sum_{i,j} w_{ij} (yhat - y)^2 / sum_{i,j} w_{ij}
    mask zeros out padded entries.
    """
    ww = w * mask
    num = ((yhat - y) ** 2 * ww).sum()
    den = ww.sum().clamp_min(1e-12)
    return num / den
