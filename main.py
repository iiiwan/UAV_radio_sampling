"""Entry point of the UAV-assisted radio-map sampling framework.

Run ``python main.py`` to start training. All hyper-parameters are set in :func:`main` and passed explicitly to the
training loop, the Ray actors and the environments.
"""

import copy
import os
import random

import numpy as np
import ray
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp.autocast_mode import autocast
from torch.cuda.amp.grad_scaler import GradScaler
from torch.utils.tensorboard import SummaryWriter

from attention_net import AttentionNet
from config import Config
from runner import RLRunner

METRIC_NAMES = ['remain_budget', 'success_rate', 'RMSE', 'delta_cov_trace', 'MI', 'F1Score', 'cov_trace']


def export_weights(network, device, local_device):
    """Return the state dict of ``network`` on ``local_device`` and restore its original placement."""
    if device != local_device:
        weights = network.to(local_device).state_dict()
        network.to(device)
    else:
        weights = network.state_dict()
    return weights


def stack_experience(rollouts):
    """Stack the drained experience buffer into the network input tensors."""
    return (torch.stack(rollouts[0], dim=0),  # (batch, sample_size+2, 4)
            torch.stack(rollouts[1], dim=0),  # (batch, sample_size+2, k_size)
            torch.stack(rollouts[2], dim=0),  # (batch, 1, 1)
            torch.stack(rollouts[3], dim=0),  # (batch, 1, 1)
            torch.stack(rollouts[4], dim=0),  # (batch, 1, 1)
            torch.stack(rollouts[5], dim=0),  # (batch, 1, 1)
            torch.stack(rollouts[6], dim=0),  # (batch, 1, 1)
            torch.stack(rollouts[7], dim=0),  # (batch, 1, 1)
            torch.stack(rollouts[8], dim=0),  # (batch, sample_size+2, 1)
            torch.stack(rollouts[9], dim=0),  # (batch, sample_size+2, k_size)
            torch.stack(rollouts[10], dim=0))  # (batch, sample_size+2, 32)


def build_checkpoint(network, optimizer, lr_decay, episode, best_perf=None):
    """Assemble the dictionary written to a checkpoint file."""
    checkpoint = {'model': network.state_dict(),
                  'optimizer': optimizer.state_dict(),
                  'episode': episode,
                  'lr_decay': lr_decay.state_dict()}
    if best_perf is not None:
        checkpoint['best_perf'] = best_perf
    return checkpoint


def train(cfg):
    """Run the asynchronous PPO training loop."""
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(str(d) for d in cfg.cuda_devices)
    device = torch.device('cuda') if cfg.use_gpu_global else torch.device('cpu')
    local_device = torch.device('cuda') if cfg.use_gpu else torch.device('cpu')

    writer = SummaryWriter(cfg.train_path)
    os.makedirs(cfg.model_path, exist_ok=True)
    os.makedirs(cfg.gifs_path, exist_ok=True)
    print('Start the UAV-assisted radio map construction task.')

    global_network = AttentionNet(cfg.input_dim, cfg.embedding_dim).to(device)
    global_optimizer = optim.Adam(global_network.parameters(), lr=cfg.lr)
    lr_decay = optim.lr_scheduler.StepLR(global_optimizer, step_size=cfg.lr_decay_step, gamma=cfg.lr_decay_gamma)

    best_perf = float('inf')
    curr_episode = 0
    if cfg.load_model:
        print('Loading model...')
        checkpoint = torch.load(os.path.join(cfg.model_path, 'checkpoint.pth'))
        global_network.load_state_dict(checkpoint['model'])
        global_optimizer.load_state_dict(checkpoint['optimizer'])
        lr_decay.load_state_dict(checkpoint['lr_decay'])
        curr_episode = checkpoint['episode']
        print('curr_episode set to ', curr_episode)
        best_checkpoint = torch.load(os.path.join(cfg.model_path, 'best_model_checkpoint.pth'))
        best_perf = best_checkpoint['best_perf']
        print('best performance so far:', best_perf)
        print(global_optimizer.state_dict()['param_groups'][0]['lr'])

    ray.init()
    num_gpus = len(cfg.cuda_devices) / cfg.num_agents if cfg.use_gpu else 0
    meta_agents = [RLRunner.options(num_gpus=num_gpus).remote(cfg, i) for i in range(cfg.num_agents)]

    # Retrieve the initial global parameters
    weights = export_weights(global_network, device, local_device)

    dp_model = nn.DataParallel(global_network)

    jobList = []
    for meta_agent in meta_agents:
        jobList.append(meta_agent.job.remote(weights, curr_episode))
        curr_episode += 1

    trainingData = []
    experience_buffer = [[] for _ in range(11)]

    try:
        while True:
            # Wait until all UAV environments have finished
            done_id, jobList = ray.wait(jobList, num_returns=cfg.num_agents)
            done_jobs = ray.get(done_id)
            random.shuffle(done_jobs)
            # perf_metrics accumulates the performance metrics of the current batch
            perf_metrics = {name: [] for name in METRIC_NAMES}
            for job in done_jobs:
                jobResults, metrics, _ = job
                for i in range(11):
                    experience_buffer[i] += jobResults[i]
                for name in METRIC_NAMES:
                    perf_metrics[name].append(metrics[name])

            if np.mean(perf_metrics['cov_trace']) < best_perf and curr_episode % cfg.checkpoint_interval == 0:
                best_perf = np.mean(perf_metrics['cov_trace'])
                print('Saving best model')
                checkpoint = build_checkpoint(global_network, global_optimizer, lr_decay, curr_episode, best_perf)
                torch.save(checkpoint, os.path.join(cfg.model_path, 'best_model_checkpoint.pth'))
                print('Saved model')

            update_done = False
            while len(experience_buffer[0]) >= cfg.batch_size:
                rollouts = copy.deepcopy(experience_buffer)
                for i in range(len(rollouts)):
                    rollouts[i] = rollouts[i][:cfg.batch_size]
                for i in range(len(experience_buffer)):
                    experience_buffer[i] = experience_buffer[i][cfg.batch_size:]
                if len(experience_buffer[0]) < cfg.batch_size:
                    update_done = True
                    experience_buffer = [[] for _ in range(11)]

                batch = stack_experience(rollouts)
                if device != local_device:
                    batch = tuple(tensor.to(device) for tensor in batch)
                (node_inputs_batch, edge_inputs_batch, current_inputs_batch, action_batch, value_batch,
                 reward_batch, value_prime_batch, target_v_batch, budget_inputs_batch, mask_batch,
                 pos_encoding_batch) = batch

                # PPO
                with torch.no_grad():
                    logp_list, value = global_network(node_inputs_batch, edge_inputs_batch, budget_inputs_batch,
                                                      current_inputs_batch, pos_encoding_batch, mask_batch)
                old_logp = torch.gather(logp_list, 1, action_batch.squeeze(1)).unsqueeze(1)  # (batch, 1, 1)
                advantage = (reward_batch + cfg.gamma * value_prime_batch - value_batch)  # (batch, 1, 1)
                entropy = (logp_list * logp_list.exp()).sum(dim=-1).mean()

                scaler = GradScaler()

                for _ in range(cfg.ppo_epochs):
                    with autocast():
                        logp_list, value = dp_model(node_inputs_batch, edge_inputs_batch, budget_inputs_batch,
                                                    current_inputs_batch, pos_encoding_batch, mask_batch)
                        logp = torch.gather(logp_list, 1, action_batch.squeeze(1)).unsqueeze(1)
                        ratios = torch.exp(logp - old_logp.detach())
                        surr1 = ratios * advantage.detach()
                        surr2 = torch.clamp(ratios, 1 - cfg.clip_ratio, 1 + cfg.clip_ratio) * advantage.detach()
                        policy_loss = -torch.min(surr1, surr2).mean()

                        mse_loss = nn.MSELoss()
                        value_loss = mse_loss(value, target_v_batch).mean()

                        entropy_loss = (logp_list * logp_list.exp()).sum(dim=-1).mean()

                        loss = policy_loss + cfg.value_loss_coef * value_loss + cfg.entropy_coef * entropy_loss
                    global_optimizer.zero_grad()
                    scaler.scale(loss).backward()
                    scaler.unscale_(global_optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(global_network.parameters(),
                                                               max_norm=cfg.max_grad_norm, norm_type=2)
                    scaler.step(global_optimizer)
                    scaler.update()

                lr_decay.step()

                perf_data = [np.nanmean(perf_metrics[name]) for name in METRIC_NAMES]
                data = [reward_batch.mean().item(), value_batch.mean().item(), policy_loss.item(),
                        value_loss.item(), entropy.item(), grad_norm.item(), target_v_batch.mean().item(),
                        *perf_data]
                trainingData.append(data)

            if len(trainingData) >= cfg.summary_window:
                write_to_tensorboard(writer, trainingData, curr_episode)
                trainingData = []

            # Broadcast the updated global weights
            if update_done:
                weights = export_weights(global_network, device, local_device)

            jobList = []
            for meta_agent in meta_agents:
                jobList.append(meta_agent.job.remote(weights, curr_episode))
                curr_episode += 1

            if curr_episode % cfg.checkpoint_interval == 0:
                print('Saving model')
                checkpoint = build_checkpoint(global_network, global_optimizer, lr_decay, curr_episode)
                torch.save(checkpoint, os.path.join(cfg.model_path, 'checkpoint.pth'))
                print('Saved model')

    except KeyboardInterrupt:
        print('CTRL_C pressed. Killing remote workers')
        for agent in meta_agents:
            ray.kill(agent)


def write_to_tensorboard(writer, tensorboardData, curr_episode, plotMeans=True):
    """Log the aggregated training statistics to tensorboard."""
    # Each row of tensorboardData is an episode and each column is a metric
    if plotMeans:
        tensorboardData = list(np.nanmean(np.array(tensorboardData), axis=0))

    (reward, value, policyLoss, valueLoss, entropy, gradNorm, returns, remain_budget, success_rate,
     RMSE, dct, MI, F1, cov_tr) = tensorboardData

    writer.add_scalar(tag='Losses/Value', scalar_value=value, global_step=curr_episode)
    writer.add_scalar(tag='Losses/Policy Loss', scalar_value=policyLoss, global_step=curr_episode)
    writer.add_scalar(tag='Losses/Value Loss', scalar_value=valueLoss, global_step=curr_episode)
    writer.add_scalar(tag='Losses/Entropy', scalar_value=entropy, global_step=curr_episode)
    writer.add_scalar(tag='Losses/Grad Norm', scalar_value=gradNorm, global_step=curr_episode)
    writer.add_scalar(tag='Perf/Reward', scalar_value=reward, global_step=curr_episode)
    writer.add_scalar(tag='Perf/Returns', scalar_value=returns, global_step=curr_episode)
    writer.add_scalar(tag='Perf/Remain Budget', scalar_value=remain_budget, global_step=curr_episode)
    writer.add_scalar(tag='Perf/Success Rate', scalar_value=success_rate, global_step=curr_episode)
    writer.add_scalar(tag='Perf/RMSE', scalar_value=RMSE, global_step=curr_episode)
    writer.add_scalar(tag='Perf/F1 Score', scalar_value=F1, global_step=curr_episode)
    writer.add_scalar(tag='GP/MI', scalar_value=MI, global_step=curr_episode)
    writer.add_scalar(tag='GP/Delta Cov Trace', scalar_value=dct, global_step=curr_episode)
    writer.add_scalar(tag='GP/Cov Trace', scalar_value=cov_tr, global_step=curr_episode)


def main():
    """Set the hyper-parameters and start training."""
    cfg = Config(
        num_agents=4,
        cuda_devices=(0,),
        use_gpu=True,
        use_gpu_global=True,

        batch_size=1024,
        lr=1e-4,
        lr_decay_step=32,
        lr_decay_gamma=0.96,
        ppo_epochs=8,
        clip_ratio=0.2,
        gamma=1.0,
        value_loss_coef=0.5,
        entropy_coef=0.0,
        max_grad_norm=10.0,

        input_dim=4,
        embedding_dim=128,

        sample_size=40,
        budget_range=(15, 16),
        sample_length=0.2,
        max_steps=256,

        folder_name='d=512',
        summary_window=8,
        checkpoint_interval=32,
        save_img_gap=500,
        load_model=False,
    )
    train(cfg)


if __name__ == '__main__':
    main()
