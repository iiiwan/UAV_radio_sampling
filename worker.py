import os
import copy
import torch
import imageio
import numpy as np

from env import Env
import scipy.signal as signal
import matplotlib.pyplot as plt
from attention_net import AttentionNet
from config import Config

def discount(x, gamma):
    return signal.lfilter([1], [1, -gamma], x[::-1], axis=0)[::-1]

class Worker:
    """Rollout worker of a single UAV agent.

    The worker interacts with the radio-map sampling environment, stores the transitions of one episode in a replay
    buffer and returns the performance metrics of the reconstructed radio map.
    """

    def __init__(self, metaAgentID, localNetwork, global_step, config, device='cuda', greedy=False, save_image=False):
        self.config = config
        # Execution device
        self.device = device
        # Whether to act greedily
        self.greedy = greedy
        # Identifier of the environment instance handled by this worker
        self.metaAgentID = metaAgentID
        # Global training step
        self.global_step = global_step
        # Whether to render the sampling trajectory
        self.save_image = save_image
        # Distance flown by the UAV between two consecutive measurements
        self.sample_length = config.sample_length
        # Number of candidate sampling locations
        self.sample_size = config.sample_size
        # Number of neighbours retained in the local connectivity graph
        self.k_size = config.k_size
        # Cumulative reward of the processed episodes
        self.reward_history = []

        # Instantiate the UAV radio-map sampling environment
        self.env = Env(config, save_image=self.save_image)
        # Load the policy network
        self.local_net = localNetwork
        # Rollout experience produced by the latest episode
        self.experience = None

    def run_episode(self, currEpisode):
        # Replay buffer of the current episode
        episode_buffer = []
        perf_metrics = dict()
        for i in range(11):
            episode_buffer.append([])

        # Flag indicating whether the energy budget has been exhausted
        done = False
        # Reset the environment and obtain the local graph along with the posterior mean and variance of each node
        node_coords, graph, node_info, node_std, budget = self.env.reset()
        # Network input features
        n_nodes = node_coords.shape[0]
        # Posterior mean of the radio-map value at each node
        node_info_inputs = node_info.reshape((n_nodes, 1))
        # Posterior standard deviation at each node
        node_std_inputs = node_std.reshape((n_nodes, 1))
        # Estimated remaining energy required to reach each node from the current position
        budget_inputs = self.calc_estimate_budget(budget, current_idx=0 )
        node_inputs = np.concatenate((node_coords, node_info_inputs, node_std_inputs), axis=1)
        node_inputs = torch.FloatTensor(node_inputs).unsqueeze(0).to(self.device)  # (1, sample_size+2, 4)
        budget_inputs = torch.FloatTensor(budget_inputs).unsqueeze(0).to(self.device)  # (1, sample_size+2, 1)

        # Collect the neighbours of every node
        edge_inputs = self.collect_neighbour_lists(graph)

        # Compute the Laplacian positional encodings
        pos_encoding = self.calculate_position_embedding(edge_inputs)
        pos_encoding = torch.from_numpy(pos_encoding).float().unsqueeze(0).to(self.device)  # (1, sample_size+2, 32)
        # Edge (adjacency) tensor of the graph
        # unsqueeze(0) adds a batch dimension to edge_inputs
        # Nodes with fewer than k_size neighbours are padded with a default value
        edge_inputs = torch.tensor(edge_inputs).unsqueeze(0).to(self.device)  # (1, sample_size+2, k_size)
        # Current position of the UAV
        current_index = torch.tensor([self.env.current_node_index]).unsqueeze(0).unsqueeze(0).to(self.device)  # (1,1,1)
        # Initialise the action mask
        mask = torch.zeros((1, self.sample_size + 2, self.k_size), dtype=torch.int64).to(self.device)

        # Start the interaction with the environment
        for i in range(self.config.max_steps):
            episode_buffer[9] += mask
            episode_buffer[10] += pos_encoding

            with torch.no_grad():
                logp_list, value = self.local_net(node_inputs, edge_inputs, budget_inputs,
                                                  current_index, pos_encoding, mask)
            # next_node (1), logp_list (1, 10), value (1,1,1)
            # Greedy acting always selects the most probable neighbour
            if self.greedy:
                action_index = torch.argmax(logp_list, dim=1).long()
            else:
                action_index = torch.multinomial(logp_list.exp(), 1).long().squeeze(1)

            episode_buffer[0] += node_inputs
            episode_buffer[1] += edge_inputs
            episode_buffer[2] += current_index
            episode_buffer[3] += action_index.unsqueeze(0).unsqueeze(0)
            episode_buffer[4] += value
            episode_buffer[8] += budget_inputs

            # Map the selected action to the index of the next waypoint
            next_node_index = edge_inputs[:, current_index.item(), action_index.item()]
            # Apply the action to the environment
            reward, done, node_info, node_std, remain_budget = self.env.step(next_node_index.item(), self.sample_length)
            # Update the graph structure and the node coordinates
            node_coords = self.env.node_coords
            # Update the sampled trajectory of the UAV
            route = self.env.route_coords.copy()

            episode_buffer[5] += torch.FloatTensor([[[reward]]]).to(self.device)

            # Collect the neighbours of every node
            edge_inputs = self.collect_neighbour_lists(self.env.graph)
            edge_inputs = torch.tensor(edge_inputs).unsqueeze(0).to(self.device)  # (1, sample_size+2, k_size)

            current_index = next_node_index.unsqueeze(0).unsqueeze(0)
            node_info_inputs = node_info.reshape(n_nodes, 1)
            node_std_inputs = node_std.reshape(n_nodes, 1)
            budget_inputs = self.calc_estimate_budget(remain_budget, current_idx=current_index.item())
            node_inputs = np.concatenate((node_coords, node_info_inputs, node_std_inputs), axis=1)
            node_inputs = torch.FloatTensor(node_inputs).unsqueeze(0).to(self.device)
            budget_inputs = torch.FloatTensor(budget_inputs).unsqueeze(0).to(self.device)
            mask = torch.zeros((1, self.sample_size + 2, self.k_size), dtype=torch.int64).to(self.device)

            # Render the sampling trajectory of the current step
            if self.save_image:
                if not os.path.exists(self.config.gifs_path):
                    os.makedirs(self.config.gifs_path)
                self.env.plot(route, self.global_step, i, self.config.gifs_path)

            # Termination: the energy budget has been exhausted
            if done:
                episode_buffer[6] = episode_buffer[4][1:]
                episode_buffer[6].append(torch.FloatTensor([[0]]).to(self.device))
                self.record_perf_metrics(perf_metrics, remain_budget, budget, success_rate=True)
                print('Episode terminated after {} steps: energy budget exhausted, remaining budget {:.4g}'.format(i, remain_budget))
                print('Sampled route: ', self.env.route)
                break
        # The energy budget was not exhausted within 256 interaction steps
        if not done:
            episode_buffer[6] = episode_buffer[4][1:]
            with torch.no_grad():
                _, value = self.local_net(node_inputs, edge_inputs, budget_inputs, current_index,
                                          pos_encoding, mask)
            episode_buffer[6].append(value.squeeze(0))
            self.record_perf_metrics(perf_metrics, remain_budget, budget, success_rate=False)
            perf_metrics['sum_reward'] = self.env.sum

        self.reward_history.append(self.env.sum)
        plt.figure()
        # Plot the cumulative reward curve
        plt.plot(self.reward_history, label='Reward')
        # Add the title and the axis labels
        plt.title('Reward Curve')
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        # Save the figure to disk
        plt.savefig('{}.png'.format(self.config.folder_name))

        # Compute the discounted returns
        reward = copy.deepcopy(episode_buffer[5])
        reward.append(episode_buffer[6][-1])
        # Cast to a one-dimensional float64 sequence so that it can be filtered by scipy
        reward_plus = np.array([float(r.cpu().numpy().reshape(-1)[0]) for r in reward], dtype=np.float64)
        discounted_rewards = discount(reward_plus, self.config.gamma)[:-1]
        discounted_rewards = discounted_rewards.tolist()
        target_v = torch.FloatTensor(discounted_rewards).unsqueeze(1).unsqueeze(1).to(self.device)

        for i in range(target_v.size()[0]):
            episode_buffer[7].append(target_v[i, :, :])

        # Assemble the rendered frames into a GIF
        if self.save_image:
            self.make_gif(self.config.gifs_path, currEpisode)

        self.experience = episode_buffer
        return perf_metrics

    def collect_neighbour_lists(self, graph):
        # Collect the neighbours of every node
        edge_inputs = []
        # Iterate over all nodes of the graph
        for node in graph.values():
            # Cast the neighbour identifiers of the current node to integers
            node_edges = list(map(int, node))
            # Append the neighbour list of the current node
            edge_inputs.append(node_edges)
        return edge_inputs

    def record_perf_metrics(self, perf_metrics, remain_budget, budget, success_rate):
        perf_metrics['remain_budget'] = remain_budget / budget
        perf_metrics['RMSE'] = self.env.gp_ipp.evaluate_RMSE(self.env.ground_truth)
        perf_metrics['F1Score'] = self.env.gp_ipp.evaluate_F1score(self.env.ground_truth)
        perf_metrics['delta_cov_trace'] = self.env.cov_trace0 - self.env.cov_trace
        perf_metrics['MI'] = self.env.gp_ipp.evaluate_mutual_info()
        perf_metrics['cov_trace'] = self.env.cov_trace
        perf_metrics['success_rate'] = success_rate

    def calc_estimate_budget(self, budget, current_idx):
        all_budget = []
        current_coord = self.env.node_coords[current_idx]
        for i, point_coord in enumerate(self.env.node_coords):
            dist_current2point, _ = self.env.prm.mycaldistance(current_coord, point_coord)
            estimate_budget = (budget - dist_current2point) / 10
            # estimate_budget = (budget - dist_current2point - dist_point2end) / budget
            all_budget.append(estimate_budget)
        return np.asarray(all_budget).reshape(i+1, 1)

    def calculate_position_embedding(self, edge_inputs):
        # Adjacency matrix
        A_matrix = np.zeros((self.sample_size+2, self.sample_size+2))
        # Degree matrix
        D_matrix = np.zeros((self.sample_size+2, self.sample_size+2))
        # Populate the adjacency matrix
        for i in range(self.sample_size+2):
            for j in range(self.sample_size+2):
                if j in edge_inputs[i] and i != j:
                    A_matrix[i][j] = 1.0
        # Populate the degree matrix
        for i in range(self.sample_size+2):
            D_matrix[i][i] = 1/np.sqrt(len(edge_inputs[i])-1)
        # Normalised graph Laplacian
        L = np.eye(self.sample_size+2) - np.matmul(D_matrix, A_matrix, D_matrix)
        # Eigendecomposition of the Laplacian yields the eigenvalues and the eigenvectors
        eigen_values, eigen_vector = np.linalg.eig(L)
        # Sort the eigenvalues in ascending order and permute the eigenvectors accordingly
        # Only the real part of the eigenvectors is retained, since the decomposition may return complex values
        idx = eigen_values.argsort()
        eigen_vector = np.real(eigen_vector[:, idx])
        # Discard the first eigenvector (associated with the zero eigenvalue, i.e. the constant vector) and keep
        # eigenvectors 2 to 33 (32 dimensions in total). They capture the local structure of the graph and are used as
        # the Laplacian positional encoding of the nodes.
        eigen_vector = eigen_vector[:,1:32+1]
        if eigen_vector.shape[1] < 32:
            # Zero-pad the embedding to 32 dimensions
            padding = np.zeros((eigen_vector.shape[0], 32 - eigen_vector.shape[1]))
            eigen_vector = np.hstack((eigen_vector, padding))
        return eigen_vector

    def make_gif(self, path, n):
        with imageio.get_writer('{}/{}_cov_trace_{:.4g}.gif'.format(path, n, self.env.cov_trace), mode='I', duration=0.5) as writer:
            for frame in self.env.frame_files:
                image = imageio.imread(frame)
                writer.append_data(image)
        print('gif complete\n')
        # Remove files
        for filename in self.env.frame_files[:-1]:
            os.remove(filename)

    def work(self, currEpisode):
        '''
        Interacts with the environment. The agent gets either gradients or experience buffer
        '''
        self.perf_metrics = self.run_episode(currEpisode)

if __name__ == '__main__':
    cfg = Config(sample_length=0.05, budget_range=(4, 6), save_img_gap=0)
    device = torch.device('cuda')
    localNetwork = AttentionNet(cfg.input_dim, cfg.embedding_dim).cuda()
    worker = Worker(1, localNetwork, 0, cfg, save_image=False)
    worker.run_episode(0)