import numpy as np
import cupy as cp
import matplotlib.pyplot as plt
from itertools import product
from classes.create_map import REM_map_create


class Gaussian2D():
    def __init__(self):
        self.length = 100
        self.max_value = None
        self.min_value = None
        self.m_true_map, self.obs_map = REM_map_create(self.length)
        # The map is sampled point-wise at every environment step, so keep it in host memory
        self.m_true_map = cp.asnumpy(self.m_true_map)

    def distribution_function(self, X):
        # Sample the ground-truth radio map at the normalised coordinates
        x1 = (X[:, 0] * (self.length - 1)).astype(int)
        x2 = (X[:, 1] * (self.length - 1)).astype(int)
        y = self.m_true_map[x1, x2]

        # The min-max range is fixed by the first call so that the scale stays comparable
        if self.max_value is None:
            self.max_value, self.min_value = np.max(y), np.min(y)
        return (y - self.min_value) / (self.max_value - self.min_value), self.obs_map



    @staticmethod
    def plot(img):
        plt.imshow(img)
        plt.colorbar()
        plt.show()

if __name__ == '__main__':
    example = Gaussian2D()
    x1 = np.linspace(0,1, 30)
    x2 = np.linspace(0,1, 30)
    x1x2 = np.array(list(product(x1, x2)))
    y, _ = example.distribution_function(x1x2)
    example.plot(y.reshape(30,30))
