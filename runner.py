import ray
import torch

from worker import Worker
from attention_net import AttentionNet

class Runner(object):
    """Actor object to start running simulation on workers.
    Gradient computation is also executed on this object."""

    def __init__(self, config, metaAgentID):
        self.config = config
        # Identifier of the current UAV agent
        self.metaAgentID = metaAgentID
        # Initialize the execution device
        self.device = torch.device('cuda') if config.use_gpu else torch.device('cpu')
        self.localNetwork = AttentionNet(config.input_dim, config.embedding_dim)
        self.localNetwork.to(self.device)

    def set_weights(self, weights):
        self.localNetwork.load_state_dict(weights)

    def singleThreadedJob(self, episodeNumber):
        # Check whether the current episode should be rendered as a GIF
        save_img = self.config.save_img_gap != 0 and episodeNumber % self.config.save_img_gap == 0
        # Build the worker and continue the rollout from the current episode
        worker = Worker(self.metaAgentID, self.localNetwork, episodeNumber, self.config,
                        self.device, save_image=save_img, greedy=False)
        worker.work(episodeNumber)
        # Collect the rollout statistics
        jobResults = worker.experience
        perf_metrics = worker.perf_metrics
        return jobResults, perf_metrics

    def job(self, global_weights, episodeNumber):
        print("Starting episode {} on meta-agent {}".format(episodeNumber, self.metaAgentID))
        # Broadcast the global weights to the current UAV agent
        self.set_weights(global_weights)
        # Run the environment interaction of a single UAV agent
        jobResults, metrics = self.singleThreadedJob(episodeNumber)

        info = {
            "id": self.metaAgentID,
            "episode_number": episodeNumber,
        }

        return jobResults, metrics, info


# ray.remote decorates a plain Python class so that it can be scheduled as a remote actor in Ray;
# num_cpus=1 reserves one CPU core for this actor, while the GPU fraction is assigned by the driver through
# RLRunner.options(num_gpus=...)
@ray.remote(num_cpus=1)
class RLRunner(Runner):
    def __init__(self, config, metaAgentID):
        super().__init__(config, metaAgentID)