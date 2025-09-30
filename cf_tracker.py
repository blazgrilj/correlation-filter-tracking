import numpy as np
import cv2
from utils.tracker import Tracker
from ex2_utils import get_patch
from ex3_utils import create_gauss_peak, create_cosine_window

class CorrelationFilterTracker(Tracker):
    def __init__(self):
        self.alpha = 0.1
        self.sigma = 2
        self.lmd = 0.6
        self.search_window = 1.1

    def name(self):
        return 'cf'

    def prepare_patch(self, gray, position, size):
        patch = get_patch(gray, position, size)[0]
        #patch = patch[0] * patch[1]
        #patch = cv2.resize(patch, (self.cosine_window.shape[1], self.cosine_window.shape[0]))
        patch = np.log1p(patch)
        patch = (patch - np.mean(patch))
        patch = patch / np.linalg.norm(patch)
        patch = patch * self.cosine_window
        return patch

    def initialize(self, image, region):
        if len(region) == 8:
            x_coords = np.array(region[::2])
            y_coords = np.array(region[1::2])
            region = [np.min(x_coords), np.min(y_coords),
                      np.max(x_coords) - np.min(x_coords) + 1,
                      np.max(y_coords) - np.min(y_coords) + 1]

        x, y, w, h = region
        self.position = (int(x + w // 2), int(y + h // 2))
        self.size = (int(w * self.search_window) | 1, int(h * self.search_window) | 1)

        self.cosine_window = create_cosine_window(self.size)
        self.G = create_gauss_peak(self.size, self.sigma)
        self.G_fft = np.fft.fft2(self.G)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        patch = self.prepare_patch(gray, self.position, self.size)

        patch_fft = np.fft.fft2(patch)
        patch_conj = np.conj(patch_fft)

        self.H = (self.G_fft * patch_conj) / (patch_fft * patch_conj + self.lmd)

    def track(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        patch = self.prepare_patch(gray, self.position, self.size)
        patch_fft = np.fft.fft2(patch)
        response = np.real(np.fft.ifft2(self.H * patch_fft))
        y_peak, x_peak = np.unravel_index(np.argmax(response), response.shape)

        width, height = self.size
        if x_peak > width / 2:
            x_peak -= width
        if y_peak > height / 2:
            y_peak -= height

        new_x = int(self.position[0] + x_peak)
        new_y = int(self.position[1] + y_peak)
        self.position = (new_x, new_y)

        patch = self.prepare_patch(gray, self.position, self.size)
        patch_fft_new = np.fft.fft2(patch)
        patch_conj_new = np.conj(patch_fft_new)
        H_new = (self.G_fft * patch_conj_new) / (patch_fft_new * patch_conj_new + self.lmd)

        self.H = (1 - self.alpha) * self.H + self.alpha * H_new

        return [
            self.position[0] - width // 2,
            self.position[1] - height // 2,
            width,
            height
        ]
