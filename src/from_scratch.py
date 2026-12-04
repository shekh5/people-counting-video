"""Own NumPy implementations of the two core Task 1 algorithms, written so the
method is visible line by line instead of hidden inside an OpenCV call.

1. Binary morphology (erosion, dilation, opening, closing) with any structuring
   element. Checked to give pixel-identical output to OpenCV (verify_scratch.py).
2. A per-pixel running single-Gaussian background model with shadow detection,
   a simpler relative of OpenCV's MOG2 (which keeps up to 5 Gaussians per pixel).

Both are selectable in params.json:
   "background": {"method": "GAUSS", ...}     "morphology": {"impl": "numpy", ...}
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# ---------------------------------------------------------------- morphology
def _window_op(mask, se, reduce_min):
    """Slide the structuring element `se` over the image.
    Erosion: a pixel stays ON only if EVERY pixel under the element is ON  (minimum).
    Dilation: a pixel turns ON if ANY pixel under the element is ON       (maximum).
    Border padding matches OpenCV: erosion pads with ON, dilation with OFF,
    so the frame edge never erodes or grows objects by itself."""
    kh, kw = se.shape
    pad_val = 255 if reduce_min else 0
    padded = np.pad(mask, ((kh // 2, kh - 1 - kh // 2), (kw // 2, kw - 1 - kw // 2)),
                    constant_values=pad_val)
    win = sliding_window_view(padded, (kh, kw))          # shape H x W x kh x kw
    under = win[..., se.astype(bool)]                     # only pixels inside the element
    return (under.min(axis=-1) if reduce_min else under.max(axis=-1)).astype(np.uint8)


def erode(mask, se, iterations=1):
    for _ in range(iterations):
        mask = _window_op(mask, se, reduce_min=True)
    return mask


def dilate(mask, se, iterations=1):
    for _ in range(iterations):
        mask = _window_op(mask, se, reduce_min=False)
    return mask


def opening(mask, se, iterations=1):
    """Erode then dilate: removes specks smaller than the element, keeps big shapes."""
    return dilate(erode(mask, se, iterations), se, iterations)


def closing(mask, se, iterations=1):
    """Dilate then erode: fills gaps/holes smaller than the element, keeps outline."""
    return erode(dilate(mask, se, iterations), se, iterations)


# ------------------------------------------------------- background model
class RunningGaussian:
    """Each pixel's background colour is modelled as one Gaussian: mean mu, variance var.

    For every new frame I:
      d = |I - mu| per channel
      foreground  if  max over channels of d > k * sigma      (k = 'k_sigma', ~2.5)
      shadow      if  foreground AND the pixel is a darker copy of the background:
                      brightness ratio r = |I| / |mu| in [shadow_lo, shadow_hi]
                      and colour distortion |I - r*mu| / |mu| < shadow_chroma
      update      only background pixels:  mu  <- (1-a) mu  + a I
                                           var <- (1-a) var + a (I-mu)^2
                  (not updating foreground stops people fading into the background)
    Output uses the same code as MOG2: 0 background, 127 shadow, 255 foreground.
    """

    def __init__(self, alpha=0.01, k_sigma=2.5, init_sigma=15.0, min_sigma=4.0,
                 shadow_lo=0.5, shadow_hi=0.95, shadow_chroma=0.10):
        self.alpha, self.k = alpha, k_sigma
        self.init_var, self.min_var = init_sigma ** 2, min_sigma ** 2
        self.slo, self.shi, self.schroma = shadow_lo, shadow_hi, shadow_chroma
        self.mu = None

    def apply(self, frame, learningRate=-1):
        I = frame.astype(np.float32)
        if self.mu is None:
            self.mu = I.copy()
            self.var = np.full_like(I, self.init_var)
            return np.zeros(frame.shape[:2], np.uint8)
        a = self.alpha if learningRate < 0 else learningRate

        diff = I - self.mu
        fg = (np.abs(diff) > self.k * np.sqrt(self.var)).any(axis=2)

        mu_norm = np.linalg.norm(self.mu, axis=2) + 1e-6
        r = np.linalg.norm(I, axis=2) / mu_norm
        distortion = np.linalg.norm(I - r[..., None] * self.mu, axis=2) / mu_norm
        shadow = fg & (r >= self.slo) & (r <= self.shi) & (distortion < self.schroma)

        bg = ~fg
        self.mu[bg] += a * diff[bg]
        self.var[bg] = np.maximum((1 - a) * self.var[bg] + a * diff[bg] ** 2, self.min_var)

        out = np.zeros(frame.shape[:2], np.uint8)
        out[fg] = 255
        out[shadow] = 127
        return out
