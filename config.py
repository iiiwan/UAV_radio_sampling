"""Hyper-parameter configuration of the UAV-assisted radio-map sampling framework."""

import os
from dataclasses import dataclass


@dataclass
class Config:
    """Training and environment hyper-parameters.

    Every field is a plain value, so an instance can be pickled by Ray and broadcast to the remote rollout workers.
    The paths of the checkpoints, tensorboard logs and rendered frames are derived from ``folder_name``.
    """

    # Distributed rollouts
    num_agents: int = 4
    cuda_devices: tuple = (0,)
    use_gpu: bool = True
    use_gpu_global: bool = True

    # Optimisation
    batch_size: int = 1024
    lr: float = 1e-4
    lr_decay_step: int = 32
    lr_decay_gamma: float = 0.96
    ppo_epochs: int = 8
    clip_ratio: float = 0.2
    gamma: float = 1.0
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 10.0

    # Network
    input_dim: int = 4
    embedding_dim: int = 128

    # Environment
    sample_size: int = 40
    budget_range: tuple = (15, 16)
    sample_length: float = 0.2
    max_steps: int = 256

    # Logging and checkpoints
    folder_name: str = 'd=512'
    summary_window: int = 8
    checkpoint_interval: int = 32
    save_img_gap: int = 500
    load_model: bool = False

    @property
    def k_size(self):
        """Width of the neighbour list of every node in the k-NN connectivity graph.

        The local graph holds ``sample_size + 2`` candidate nodes, one of which is replaced by the current UAV position,
        so connecting every node to all of its peers requires ``sample_size + 2`` neighbours; the same width is used by
        the fixed-shape edge and action-mask tensors of the policy network.
        """
        return self.sample_size + 2

    @property
    def model_path(self):
        """Directory holding the checkpoints."""
        return os.path.join('model', self.folder_name)

    @property
    def train_path(self):
        """Directory holding the tensorboard logs."""
        return os.path.join('train', self.folder_name)

    @property
    def gifs_path(self):
        """Directory holding the rendered sampling trajectories."""
        return os.path.join('kGP_gif', self.folder_name)
