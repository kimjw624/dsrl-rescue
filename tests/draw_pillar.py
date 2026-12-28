"""Drawn pictures of coloured pillars (the camera's lens included), to test distances from colour."""
import cv2
import numpy as np


class Scene:
    def __init__(self, cam, size) -> None:
        self.cam = cam.scaled(size); w, h = size; self.size = size
        u, v = np.meshgrid(np.arange(w) + 0.0, np.arange(h) + 0.0)
        q = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2), self.cam.K, self.cam.dist).reshape(h, w, 2)
        self.b = -np.arctan(q[..., 0]).astype(np.float32); self.e = (q[..., 1] * np.cos(self.b)).astype(np.float32); self.px = 1.0 / self.cam.K[0, 0]

    def picture(self, pillars, rng, blur=1.0, shade=0.5, noise=4.0) -> np.ndarray:
        """pillars: (distance of the axis, direction to the left [rad], width, lowest and highest point against the camera [m]); far ones first"""
        w, h = self.size; bg = cv2.resize(rng.integers(50, 170, (h // 40, w // 40, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
        grey = bg.mean(2, keepdims=True); out = (grey + 0.25 * (bg - grey)).astype(np.float32)                    # dull surroundings
        for d, at, width, low, high in pillars:
            half = np.arcsin(width / 2 / d); x = (self.b - at) / half; near = d - width / 2
            c = np.clip((1 - np.abs(x)) * half / self.px * np.cos(self.b) ** 2 + 0.5, 0, 1) * np.clip((high / near + self.e) / self.px + 0.5, 0, 1) * np.clip((-low / near - self.e) / self.px + 0.5, 0, 1)
            light = 1 - shade * np.clip(0.5 + 0.5 * x, 0, 1) ** 2                                                # one side in the shade
            out = out * (1 - c[..., None]) + c[..., None] * light[..., None] * np.array([35, 30, 190], np.float32)
        out = cv2.GaussianBlur(out, (0, 0), blur) if blur else out
        return np.clip(out + rng.normal(0, noise, out.shape), 0, 255).astype(np.uint8)
