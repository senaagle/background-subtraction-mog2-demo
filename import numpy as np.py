import numpy as np


class SenaMOG2:
    def __init__(self, history=500, var_threshold=16.0, detect_shadows=True, n_mixtures=5):
        self.history = history
        self.var_threshold = var_threshold
        self.detect_shadows = detect_shadows
        self.K = n_mixtures
        self.alpha = 1.0 / history
        self.bg_ratio = 0.9
        self.init_var = 15.0
        self.min_var = 4.0
        self.init_weight = 0.05
        self.initialized = False

    def _initialize(self, frame):
        H, W, C = frame.shape
        self.H, self.W, self.C = H, W, C
        self.means = np.zeros((H, W, self.K, C), dtype=np.float32)
        self.vars = np.full((H, W, self.K), self.init_var, dtype=np.float32)
        self.weights = np.zeros((H, W, self.K), dtype=np.float32)

        self.means[:, :, 0, :] = frame.astype(np.float32)
        self.weights[:, :, 0] = 1.0
        self.initialized = True

    def apply(self, frame):
        if not self.initialized:
            self._initialize(frame)
            return np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)

        img = frame.astype(np.float32)
        img_exp = img[:, :, np.newaxis, :]

        diff = img_exp - self.means
        dist_sq = np.sum(diff ** 2, axis=-1) / self.C

        matches = dist_sq < (self.var_threshold * self.vars)
        any_match = np.any(matches, axis=-1)
        first_match_idx = np.argmax(matches, axis=-1)

        fitness = self.weights / (np.sqrt(self.vars) + 1e-6)
        order = np.argsort(-fitness, axis=-1)

        sorted_weights = np.take_along_axis(self.weights, order, axis=-1)
        cum_weights = np.cumsum(sorted_weights, axis=-1)

        is_bg_sorted = np.zeros_like(sorted_weights, dtype=bool)
        is_bg_sorted[:, :, 0] = True
        is_bg_sorted[:, :, 1:] = cum_weights[:, :, :-1] < self.bg_ratio

        inv_order = np.argsort(order, axis=-1)
        is_bg = np.take_along_axis(is_bg_sorted, inv_order, axis=-1)

        matched_is_bg = np.take_along_axis(is_bg, first_match_idx[:, :, np.newaxis], axis=-1)[:, :, 0]
        is_foreground = (~any_match) | (~matched_is_bg)

        mask = np.zeros((self.H, self.W), dtype=np.uint8)
        mask[is_foreground] = 255

        if self.detect_shadows:
            bg_mean = np.take_along_axis(self.means, order[:, :, 0:1, np.newaxis], axis=2)[:, :, 0, :]
            bg_norm = np.linalg.norm(bg_mean, axis=-1) + 1e-6
            img_norm = np.linalg.norm(img, axis=-1) + 1e-6
            ratio = img_norm / bg_norm
            cos_sim = np.sum(img * bg_mean, axis=-1) / (img_norm * bg_norm)

            is_shadow = is_foreground & (ratio > 0.45) & (ratio < 0.95) & (cos_sim > 0.98)
            mask[is_shadow] = 127

        alpha = self.alpha
        self.weights *= (1.0 - alpha)

        match_one_hot = np.zeros_like(self.weights)
        rows, cols = np.meshgrid(np.arange(self.H), np.arange(self.W), indexing="ij")
        match_one_hot[rows, cols, first_match_idx] = any_match.astype(np.float32)

        self.weights += alpha * match_one_hot
        rho = alpha / (self.weights + 1e-6)
        rho_masked = rho * match_one_hot

        self.means += rho_masked[:, :, :, np.newaxis] * diff
        self.vars += rho_masked * (dist_sq - self.vars)
        self.vars = np.maximum(self.vars, self.min_var)

        no_match = ~any_match
        if np.any(no_match):
            weakest_idx = order[:, :, -1]
            nm_rows = rows[no_match]
            nm_cols = cols[no_match]
            nm_k = weakest_idx[no_match]

            self.means[nm_rows, nm_cols, nm_k] = img[no_match]
            self.vars[nm_rows, nm_cols, nm_k] = self.init_var
            self.weights[nm_rows, nm_cols, nm_k] = self.init_weight

        self.weights /= (np.sum(self.weights, axis=-1, keepdims=True) + 1e-6)
        return mask