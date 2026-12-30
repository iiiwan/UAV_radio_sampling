import numpy as np
import copy

from itertools import product
from matplotlib import pyplot as plt
from gp_ipp import GaussianProcessForIPP
from classes.Gaussian2D import Gaussian2D
from classes.graph_generater import graph_generater


class Env():
    """UAV radio-map sampling environment.

    The UAV sequentially visits waypoints over a region of interest and collects sparse received-signal-strength
    measurements. The collected samples are used to train a Gaussian-process surrogate, and the reward reflects the
    reduction of the posterior uncertainty of the reconstructed radio map.
    """

    def __init__(self, config, start=None, obstacle=[], save_image=False, seed=None):
        self.config = config
        # Extent of the square region (in metres)
        self.length = 100
        # Number of candidate sampling locations
        self.sample_size = config.sample_size
        # Number of neighbours retained in the local connectivity graph
        self.k_size = config.k_size
        # Range from which the UAV energy budget is drawn
        self.budget_range = config.budget_range
        # Energy budget of the UAV
        self.budget = np.random.uniform(*self.budget_range)
        # Obstacle occupancy map (1 = building blockage)
        self.obstacle = obstacle
        # Sampled trajectory of the UAV
        self.route_coords = []
        # Random seed
        self.seed = seed
        # Index of the node currently occupied by the UAV
        self.current_node_index = 0

        # underlying distribution
        self.underlying_distribution = None
        self.ground_truth = None

        # GP
        self.gp_ipp = None
        self.node_info, self.node_std = None, None
        self.budget0 = copy.deepcopy(self.budget)
        self.cov_trace = None

        # start point
        self.current_node_index = 0
        self.route = []
        # Accumulated episode reward
        self.sum = 0

        self.save_image = save_image
        self.frame_files = []


    def reset(self, seed=None):
        if seed:
            np.random.seed(seed)
        else:
            np.random.seed(self.seed)

        # Generate the ground-truth radio map
        self.underlying_distribution = Gaussian2D()
        self.ground_truth, self.obstacle = self.get_ground_truth()

        # Generate the initial position of the UAV
        while True:
            # Random initial position within the unit square
            start = np.random.rand(1, 2)
            # Map the normalised position onto the discretised obstacle map
            start_grid_x = int(start[0][0] * self.length)
            start_grid_y = int(start[0][1] * self.length)
            # Reject positions that fall inside a building
            if self.obstacle[start_grid_x][start_grid_y] == 0:  # 0 denotes a free cell
                self.start = start
                break
            else:
                # Resample until a collision-free position is found
                continue

        # Initialise the generator of the local connectivity graph
        self.prm = graph_generater(self.sample_size, self.obstacle, self.start, self.k_size)
        self.node_coords, self.graph = self.prm.create_graph(saveImage=False, seed=seed, currocoord=self.start,
                                                             curridx=self.current_node_index)

        # Initialise the Gaussian process surrogate
        self.gp_ipp = GaussianProcessForIPP(self.node_coords)
        # Posterior mean and variance at the current candidate locations
        self.node_info, self.node_std = self.gp_ipp.update_node()

        # Initialise the evaluation metrics over the whole region
        self.cov_trace = self.gp_ipp.evaluate_cov_trace()
        self.cov_trace0 = self.cov_trace

        # Keep a copy of the initial state
        self.budget = copy.deepcopy(self.budget0)

        # start point
        self.current_node_index = 0
        self.route = []
        self.route.append(self.current_node_index)
        self.route_coords = [self.node_coords[self.current_node_index]]
        self.sum = 0
        np.random.seed(None)

        return self.node_coords, self.graph, self.node_info, self.node_std, self.budget

    def step(self, next_node_index, sample_length, measurement=True):
        # Shortest-path distance and trajectory between the current and the next waypoint
        dist, path_to_next = self.prm.mycaldistance(self.node_coords[self.current_node_index] , self.node_coords[next_node_index])
        path_to_next = [int(x) for x in path_to_next]
        # Skip the first waypoint of path_to_next and append the remaining ones to the sampled trajectory
        self.route_coords.extend([self.node_coords[point] for point in path_to_next[1:]])

        reward = 0

        done = True if self.budget <= 0 else False

        observed_value,_ = self.underlying_distribution.distribution_function(
            self.node_coords[next_node_index].reshape(-1, 2))
        observed_value = observed_value + np.random.normal(0, 1e-10)

        d = np.linalg.norm(self.node_coords[self.current_node_index] - self.node_coords[next_node_index])
        r2 = abs(self.node_info[self.current_node_index] - self.node_info[next_node_index])/d
        self.gp_ipp.add_observed_point(self.node_coords[next_node_index], observed_value)

        # Update the Gaussian process posterior
        self.gp_ipp.update_gp()

        # Rebuild the local connectivity graph around the new position
        self.node_coords, self.graph = self.prm.create_graph(saveImage=False, currocoord=self.node_coords[next_node_index], curridx= next_node_index)

        # Refresh the GP predictions at the new candidate locations; for the k-nearest-neighbour variant the GP must be
        # refitted before the posterior covariance trace is evaluated
        self.gp_ipp.new_coords(self.node_coords)
        self.node_info, self.node_std = self.gp_ipp.update_node()
        # Required by the k-GP formulation
        self.gp_ipp.update_gp()

        cov_trace = self.gp_ipp.evaluate_cov_trace()

        # Penalise revisiting a recently sampled location
        if next_node_index in self.route[-2:]:
            reward += -0.1

        # Reward proportional to the reduction of posterior uncertainty
        elif self.cov_trace > cov_trace:
            reward += (self.cov_trace - cov_trace) / self.cov_trace
            reward += r2 * 0.02

        self.cov_trace = cov_trace

        if done:
            reward -= cov_trace / (self.length * self.length)

        self.sum = self.sum + reward

        self.budget -= dist
        self.current_node_index = next_node_index
        self.route.append(next_node_index)

        return reward, done, self.node_info, self.node_std, self.budget


    def get_ground_truth(self):
        x1 = np.linspace(0, 1, self.length)
        x2 = np.linspace(0, 1, self.length)
        x1x2 = np.array(list(product(x1, x2)))
        ground_truth, obs_map = self.underlying_distribution.distribution_function(x1x2)
        return ground_truth, obs_map

    def plot(self, route, n, step, path, testID=0, CMAES_route=True, sampling_path=False):
        # Plotting shorest path
        plt.switch_backend('agg')
        self.gp_ipp.plot(self.ground_truth, self.obstacle)
        if CMAES_route:
            pointsToDisplay = route
        else:
            pointsToDisplay = [(self.prm.findPointsFromNode(path)) for path in route]
        x = [item[0] for item in pointsToDisplay]
        y = [item[1] for item in pointsToDisplay]
        for i in range(len(x)-1):
            plt.plot(x[i:i+2], y[i:i+2], c='black', linewidth=1, zorder=5)
        if sampling_path:
            pointsToDisplay2 = [(self.prm.findPointsFromNode(path)) for path in sampling_path]
            x0 = [item[0] for item in pointsToDisplay2]
            y0 = [item[1] for item in pointsToDisplay2]
            x1 = [item[0] for item in pointsToDisplay2[:3]]
            y1 = [item[1] for item in pointsToDisplay2[:3]]
            for i in range(len(x0) - 1):
                plt.plot(x0[i:i + 2], y0[i:i + 2], c='white', linewidth=4, zorder=5, alpha=1- 0.2 * i / len(x0))
            for i in range(len(x1) - 1):
                plt.plot(x1[i:i + 2], y1[i:i + 2], c='red', linewidth=4, zorder=6)

        plt.suptitle('Budget: {:.4g}/{:.4g},  Cov trace: {:.4g}'.format(
            self.budget, self.budget0, self.cov_trace))
        plt.tight_layout()
        plt.savefig('{}/{}_{}_{}_samples.png'.format(path, n, testID, step, self.sample_size), dpi=150)
        frame = '{}/{}_{}_{}_samples.png'.format(path, n, testID, step, self.sample_size)
        self.frame_files.append(frame)