# DRL-ASU: UAV-Enabled Adaptive Radio Sampling

Reference implementation of **DRL-ASU**, a deep reinforcement learning framework for UAV-enabled adaptive radio
sampling, which constructs high-quality radio environment maps (REMs) in unknown environments by informative path
planning.

> Junyi Lin, Tao Wu, Hongjun Wang, Chao Dong, Zhexian Shen, Mingjin Zhang and Jiannong Cao,
> "UAV-Enabled Adaptive Radio Sampling for High-Quality Radio Environment Map Construction in Unknown Environments,"
> *IEEE Transactions on Mobile Computing*, vol. 26, no. 1, pp. 146–161, Jan. 2027.

A UAV sequentially visits waypoints, collects sparse received signal strength measurements, and maintains a
Gaussian-process (GP) surrogate of the REM. Unlike purely uncertainty-driven sampling, the agent optimises a
**dual-information metric** that couples the reduction of the posterior uncertainty with the magnitude of the local
signal variation, which suppresses the structural artefacts that GP-only objectives produce around unknown buildings
and transmitters. The sequential decision problem is solved by an attention-based policy trained with multi-environment
PPO over Ray actors.

## Method at a glance

| Component | Paper concept | Implementation |
|---|---|---|
| Graph abstraction | Obstacle-aware PRM generation | [`classes/graph_generater.py`](classes/graph_generater.py) |
| REM ground truth | Shadow-fading field over random buildings and transmitters | [`classes/create_map.py`](classes/create_map.py) |
| GP surrogate | k-nearest-neighbour GP with a Matérn kernel, posterior mean/variance | [`gp_ipp.py`](gp_ipp.py) |
| Reward | Dual-information metric: relative covariance-trace reduction + normalised signal variation | [`env.py`](env.py) |
| Policy | Attention encoder–decoder with Laplacian positional encoding | [`attention_net.py`](attention_net.py) |
| Training | Multi-environment PPO with asynchronous Ray rollouts | [`main.py`](main.py), [`runner.py`](runner.py), [`worker.py`](worker.py) |

At every step the UAV is placed inside a local connectivity graph that is rebuilt around its current position: a set of
candidate waypoints is sampled locally, connected through a k-nearest-neighbour graph whose edges are validated by a
Bresenham line-of-sight test against the building occupancy map, and the shortest-path distances are obtained with
Dijkstra. The policy then selects the next waypoint from this graph, and the energy budget is decremented by the
travelled path length.

## Repository structure

```
.
├── main.py                    # entry point: hyper-parameters, PPO training loop, tensorboard logging
├── config.py                  # Config dataclass (broadcast to the Ray actors) and derived paths
├── attention_net.py           # attention-based policy/value network
├── env.py                     # UAV sampling environment: graph, GP updates, reward, metrics, rendering
├── gp_ipp.py                  # Gaussian-process surrogate and information-theoretic quantities
├── runner.py                  # Ray actor wrapping one UAV agent
├── worker.py                  # single-agent rollout and experience collection
└── classes
    ├── create_map.py          # ground-truth REM synthesis (shadow fading, buildings, transmitters)
    ├── obstacle.py            # random building occupancy maps
    ├── graph_generater.py     # obstacle-aware PRM generation, collision test, shortest paths
    ├── Graph.py               # graph structure and Dijkstra
    ├── Gaussian2D.py          # ground-truth field sampling and normalisation
    └── Utils.py               # map rendering helpers
```

## Requirements

The code was developed and tested with:

| Package | Version |
|---|---|
| Python | 3.11.6 |
| PyTorch | 2.1.0 (+ CUDA 12.1) |
| Ray | 2.32.0 |
| CuPy | 13.2.0 |
| scikit-learn | 1.3.2 |
| NumPy | 1.26.4 |
| SciPy | 1.17.1 |
| Matplotlib | 3.8.3 |
| TensorBoard | 2.13.0 |
| imageio | (with the `imageio-ffmpeg`/Pillow backend for GIF export) |

```bash
pip install torch ray[default] cupy-cuda12x scikit-learn numpy scipy matplotlib tensorboard imageio
```

A CUDA-capable GPU is required: the radio-map synthesis is implemented with CuPy, and the policy is trained on the GPU.

The ground-truth REM is synthesised on the fly by [`classes/create_map.py`](classes/create_map.py) (shadow fading over
random buildings and transmitters), so no dataset has to be downloaded. Training on a richer or more realistic
simulated dataset is expected to improve the results further: this generator is the only source of supervision for the
GP surrogate and the policy, so a dataset with more realistic propagation (ray-traced multi-path, antenna patterns,
correlated shadowing) or with layouts closer to the deployment site would narrow the gap between simulation and field
measurements. The generator is isolated behind
[`Gaussian2D.distribution_function`](classes/Gaussian2D.py), which only has to return the field values together with
the building occupancy map, so such a dataset can be plugged in by replacing that class.

## Quick start

```bash
python main.py
```

Training runs until it is interrupted with `Ctrl+C`. Hyper-parameters are set explicitly in `main()` of
[`main.py`](main.py); [`config.py`](config.py) only defines the defaults and the directories derived from
`folder_name`.

Artifacts produced under the working directory:

```
model/<folder_name>/checkpoint.pth              # periodic checkpoint (model, optimiser, LR scheduler, episode)
model/<folder_name>/best_model_checkpoint.pth   # best mean posterior covariance trace
train/<folder_name>/                            # tensorboard event files
kGP_gif/<folder_name>/<episode>_cov_trace_*.gif # rendered sampling trajectories
<folder_name>.png                               # per-episode reward curve
```

Rendering is controlled by `save_img_gap`: every step of the selected episodes is drawn as a three-panel figure
(ground truth, posterior mean, posterior standard deviation) and assembled into a GIF, and `save_img_gap=0` disables
it. Rendering dominates the wall-clock time of an episode, so it is disabled by default during training.

To resume from a checkpoint, set `load_model=True` after placing the checkpoint under `model/<folder_name>/`.

## Main hyper-parameters

| Field | Meaning |
|---|---|
| `num_agents` | number of parallel UAV environments (Ray actors) |
| `cuda_devices` | GPU ids made visible; also determines the per-actor GPU fraction |
| `sample_size` | candidate waypoints generated around the current position per decision (`sample_size + 2` graph nodes) |
| `budget_range` | range from which the UAV energy budget is drawn |
| `max_steps` | hard cap on the episode length |
| `batch_size` | transitions per PPO update |
| `ppo_epochs` / `clip_ratio` | PPO inner epochs and clipping range |
| `gamma` | discount factor of the advantage estimate |
| `entropy_coef` | entropy regularisation weight |
| `lr` / `lr_decay_step` / `lr_decay_gamma` | Adam learning rate and its step decay |
| `embedding_dim` | width of the attention embeddings |
| `summary_window` | number of updates aggregated before a tensorboard write |
| `checkpoint_interval` | episode interval of checkpointing |

Logged metrics include the episode reward, the remaining energy budget, the sampling success rate, the REM
reconstruction RMSE, the F1 score of the reconstructed field, the posterior covariance trace and its per-step
reduction, and the mutual information gain.

## Self-contained checks

Each core module can be exercised on its own, from the repository root:

```bash
python attention_net.py          # forward/backward pass of the policy network with dummy tensors
python worker.py                 # one short episode with a reduced energy budget (requires a GPU)
python gp_ipp.py                 # fit the GP surrogate on 60 random measurements and plot its posterior
python -m classes.Gaussian2D     # sample the ground-truth radio map and display it
```

The GP and ground-truth checks open a matplotlib figure window; the episode check also writes the reward curve
`<folder_name>.png` of that episode.

## Acknowledgements

The code base is adapted from the open-source project
**[CAtNIPP](https://github.com/marmotlab/CAtNIPP)** (Context-Aware Attention-based Network for Informative Path
Planning). The overall structure of this repository, the asynchronous multi-environment PPO training loop over Ray
actors, the attention-based policy network and the informative path planning environment with its Gaussian-process
surrogate are all inherited from CAtNIPP, and were adapted here to the UAV-enabled radio-map construction task with a
dual-information sampling reward, an energy budget constraint and a shadow-fading REM generator. We sincerely thank the
authors for making their code publicly available; if you build on this repository, please also consider citing their
work.

```bibtex
@inproceedings{cao2022catnipp,
  title     = {Context-Aware Attention-based Network for Informative Path Planning},
  author    = {Cao, Yuhong and Wang, Yizhuo and Vashisth, Apoorva and Fan, Haolin and Sartoretti, Guillaume},
  booktitle = {6th Annual Conference on Robot Learning},
  year      = {2022}
}
```

## Citation

```bibtex
@article{lin2027uav,
  author={Lin, Junyi and Wu, Tao and Wang, Hongjun and Dong, Chao and Shen, Zhexian and Zhang, Mingjin and Cao, Jiannong},
  journal={IEEE Transactions on Mobile Computing}, 
  title={UAV-Enabled Adaptive Radio Sampling for High-Quality Radio Environment Map Construction in Unknown Environments}, 
  year={2027},
  volume={26},
  number={1},
  pages={146-161},
  keywords={Autonomous aerial vehicles;Modeling;Construction;Path planning;Optimization;Measurement;Uncertainty;Educational institutions;Tin;Training;Data sampling;deep reinforcement learning;information path planning;radio environment map;uncrewed aerial vehicle},
  doi={10.1109/TMC.2026.3737955}}
```
