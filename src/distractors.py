import numpy as np


class ExogenousDistractor:
    """
    Controlled exogenous background distractor injector for MetaDrive top-down BEV images.
    Modifies ONLY pure-white background pixels (non-drivable, non-agent exogenous space)
    so road geometry, lane markings, ego vehicle, and surrounding traffic remain 100% intact.

    Levels:
      0: Clean (no background modification)
      1: Static urban clutter (scene-seeded buildings / vegetation blocks)
      2: Dynamic lighting & drifting urban texture (time-varying exogenous dynamics)
      3: High-entropy spatiotemporal exogenous chaos (extreme OOD background entropy)
    """

    def __init__(self, level: int = 0, seed: int = 0):
        self.level = int(level)
        self.seed = int(seed)
        self.rng = np.random.RandomState(self.seed)
        self._bg_canvas = None
        self._phase = self.rng.uniform(0, 2 * np.pi, size=4)
        self._palette = self.rng.randint(40, 220, size=(8, 3), dtype=np.int32)

    def reset(self, seed: int):
        self.seed = int(seed)
        self.rng = np.random.RandomState(self.seed)
        self._bg_canvas = None
        self._phase = self.rng.uniform(0, 2 * np.pi, size=4)
        self._palette = self.rng.randint(40, 220, size=(8, 3), dtype=np.int32)

    def _build_static_canvas(self, h: int, w: int) -> np.ndarray:
        canvas = np.full((h, w, 3), self.rng.randint(180, 240, size=3), dtype=np.uint8)
        # Draw random non-interactive building / foliage rectangles
        for _ in range(18):
            bh = self.rng.randint(6, max(7, h // 3))
            bw = self.rng.randint(6, max(7, w // 3))
            y0 = self.rng.randint(0, max(1, h - bh))
            x0 = self.rng.randint(0, max(1, w - bw))
            color = self._palette[self.rng.randint(0, len(self._palette))]
            canvas[y0:y0 + bh, x0:x0 + bw] = color.astype(np.uint8)
        return canvas

    def apply(self, img: np.ndarray, step: int = 0) -> np.ndarray:
        """
        img: (H, W, 3) uint8 RGB top-down BEV image.
        Returns: (H, W, 3) uint8 RGB image with exogenous background modified.
        """
        if self.level == 0:
            return img

        h, w, _ = img.shape
        # Pure white pixels in MetaDrive topdown correspond strictly to off-road background
        bg_mask = (img[:, :, 0] >= 250) & (img[:, :, 1] >= 250) & (img[:, :, 2] >= 250)
        if not bg_mask.any():
            return img

        out = img.copy()

        if self._bg_canvas is None or self._bg_canvas.shape[:2] != (h, w):
            self._bg_canvas = self._build_static_canvas(h, w)

        if self.level == 1:
            out[bg_mask] = self._bg_canvas[bg_mask]
            return out

        if self.level == 2:
            # Drifting urban texture + smooth spatiotemporal lighting wave
            shift_y = int(step * 1) % h
            shift_x = int(step * 2) % w
            drifted = np.roll(np.roll(self._bg_canvas, shift_y, axis=0), shift_x, axis=1)
            yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
            wave = 35.0 * np.sin(2 * np.pi * (yy * 1.5 + 0.04 * step) + self._phase[0]) + \
                   25.0 * np.cos(2 * np.pi * (xx * 1.5 - 0.03 * step) + self._phase[1])
            bg = np.clip(drifted.astype(np.float32) + wave[:, :, None], 0, 255).astype(np.uint8)
            out[bg_mask] = bg[bg_mask]
            return out

        # Level 3: High-entropy structured spatiotemporal clutter (8x8 shifting high-contrast blocks + wave)
        # Uses 8x8 macro-blocks so 4x4 strided Conv2d cannot trivially average out to uniform gray
        step_rng = np.random.RandomState((self.seed * 10007 + (step // 3) * 97) % (2**31 - 1))
        bh, bw = max(1, h // 8), max(1, w // 8)
        blocks = step_rng.randint(15, 245, size=(bh, bw, 3), dtype=np.uint8)
        grid = np.repeat(np.repeat(blocks, 8, axis=0), 8, axis=1)[:h, :w, :]
        shift_y = int(step * 2) % h
        shift_x = int(step * 3) % w
        grid = np.roll(np.roll(grid, shift_y, axis=0), shift_x, axis=1)
        yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
        wave = 45.0 * np.sin(2 * np.pi * (yy * 2.0 + 0.06 * step) + self._phase[2]) + \
               35.0 * np.cos(2 * np.pi * (xx * 2.0 - 0.05 * step) + self._phase[3])
        bg = np.clip(grid.astype(np.float32) + wave[:, :, None], 0, 255).astype(np.uint8)
        out[bg_mask] = bg[bg_mask]
        return out
