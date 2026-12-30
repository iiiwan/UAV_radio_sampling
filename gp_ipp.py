import warnings
from itertools import product
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import mean_squared_error
from sklearn.neighbors import NearestNeighbors
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from classes.Gaussian2D import Gaussian2D


class GaussianProcessForIPP():
    """Gaussian-process surrogate of the radio map used for informative path planning.

    The surrogate provides the posterior mean and variance at the candidate sampling locations and evaluates the
    reconstruction quality (RMSE, F1 score, posterior covariance trace and mutual information).
    """

    def __init__(self, node_coords):
        self.length = 100
        self.kernel = Matern(length_scale=0.45)
        self.gp = GaussianProcessRegressor(kernel=self.kernel, optimizer=None, n_restarts_optimizer=0)
        self.observed_points = []
        self.observed_value = []
        self.node_coords = node_coords

    def new_coords(self, coords):
        self.node_coords =coords

    def add_observed_point(self, point_pos, value):
        self.observed_points.append(point_pos)
        self.observed_value.append(value)


    def update_gp(self):
        if self.observed_points:
            X = np.array(self.observed_points).reshape(-1,2)
            y = np.array(self.observed_value).reshape(-1,1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.gp.fit(X, y)


    def update_node(self):
        K = 5
        K_gp = len(self.observed_points) >= K

        if self.observed_points and K_gp:
            X = np.array(self.observed_points).reshape(-1, 2)
            y = np.array(self.observed_value).reshape(-1, 1)

            nbrs = NearestNeighbors(n_neighbors=K, algorithm='ball_tree').fit(X)

            # Lists holding the posterior predictive mean and uncertainty of each node
            y_pred = []
            std = []

            # Iterate over every candidate location in self.node_coords
            for node in self.node_coords:
                # Retrieve the K nearest measurements of the current node
                _, indices = nbrs.kneighbors([node])

                # Select the local training subset X_knn and y_knn
                X_knn = X[indices[0]]
                y_knn = y[indices[0]]

                # Refit the Gaussian process on the K-nearest measurements
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.gp.fit(X_knn, y_knn)

                # Posterior prediction at the current node
                p, r = self.gp.predict([node], return_std=True)

                # Store the posterior mean and the posterior uncertainty
                y_pred.append(p[0])  # posterior mean
                std.append(r[0])  # posterior standard deviation
            y_pred = np.array(y_pred)
            std = np.array(std)
        else:
            y_pred, std = self.gp.predict(self.node_coords, return_std=True)

        return y_pred, std

    def evaluate_RMSE(self, y_true):
        x1 = np.linspace(0, 1, self.length)
        x2 = np.linspace(0, 1, self.length)
        x1x2 = np.array(list(product(x1, x2)))
        y_pred = self.gp.predict(x1x2)
        RMSE = np.sqrt(mean_squared_error(y_pred, y_true))
        return RMSE

    def evaluate_F1score(self, y_true):
        x1 = np.linspace(0, 1, self.length)
        x2 = np.linspace(0, 1, self.length)
        x1x2 = np.array(list(product(x1, x2)))
        score = self.gp.score(x1x2,y_true)
        return score

    def evaluate_cov_trace(self, X=None):
        if X is None:
            x1 = np.linspace(0, 1, self.length)
            x2 = np.linspace(0, 1, self.length)
            X = np.array(list(product(x1, x2)))
        _, std = self.gp.predict(X, return_std=True)
        trace = np.sum(std*std)
        return trace

    def evaluate_mutual_info(self, X=None):
        if X is None:
            x1 = np.linspace(0, 1, self.length)
            x2 = np.linspace(0, 1, self.length)
            X = np.array(list(product(x1, x2)))
        n_sample = X.shape[0]
        _, cov = self.gp.predict(X, return_cov=True)
        
        mi = (1 / 2) * np.log(np.linalg.det(0.01*cov.reshape(n_sample, n_sample) + np.identity(n_sample)))
        return mi

    def plot(self, y_true, obs_map):
        x1 = np.linspace(0, 1, self.length)
        x2 = np.linspace(0, 1, self.length)

        x1x2 = np.array(list(product(x1, x2)))
        self.update_gp()
        y_pred, std = self.gp.predict(x1x2, return_std=True)

        X0p, X1p = x1x2[:, 0].reshape(self.length, self.length), x1x2[:, 1].reshape(self.length, self.length)
        std = std.reshape(self.length, self.length)

        y_true_masked = np.ma.masked_where(obs_map == 1, y_true.reshape(self.length, self.length))
        y_pred_masked = np.ma.masked_where(obs_map == 1, y_pred.reshape(self.length, self.length))

        plt.figure(figsize=(15, 5))  # the aspect ratio keeps the panels square
        y_true = y_true.reshape(self.length, self.length)
        plt.subplot(1, 3, 1) # ground truth
        plt.title('Ground truth')
        plt.pcolormesh(X0p, X1p, y_true_masked, shading='auto', vmin=0, vmax=1, cmap='jet')
        plt.subplot(1, 3, 3) # stddev
        plt.title('Predict std')
        plt.pcolormesh(X0p, X1p, std, shading='auto', vmin=0, vmax=1, cmap='jet')
        plt.subplot(1, 3, 2) # mean
        plt.title('Predict mean')
        plt.pcolormesh(X0p, X1p, y_pred_masked, shading='auto', vmin=0, vmax=1, cmap='jet')
        plt.xlim((0, 1))
        plt.ylim((0, 1))

if __name__ == '__main__':
    example = Gaussian2D()
    x1 = np.linspace(0, 1, 100)
    x2 = np.linspace(0, 1, 100)
    x1x2 = np.array(list(product(x1, x2)))
    y_true, obs_map = example.distribution_function(x1x2)

    # Feed a sparse set of measurements to the surrogate
    node_coords = np.random.uniform(0, 1, (60, 2))
    gp_ipp = GaussianProcessForIPP(node_coords)
    for i in range(node_coords.shape[0]):
        value, _ = example.distribution_function(node_coords[i].reshape(-1, 2))
        gp_ipp.add_observed_point(node_coords[i], value)
        gp_ipp.update_gp()
        gp_ipp.update_node()

    print('posterior covariance trace:', gp_ipp.evaluate_cov_trace())
    print('RMSE:', gp_ipp.evaluate_RMSE(y_true))
    print('F1 score:', gp_ipp.evaluate_F1score(y_true))
    print('kernel:', gp_ipp.gp.kernel_)

    gp_ipp.plot(y_true, obs_map)
    plt.show()







