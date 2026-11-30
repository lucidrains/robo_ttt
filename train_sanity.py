# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "einx",
#     "einops",
#     "fire",
#     "rotary-embedding-torch",
#     "termcolor",
#     "torch",
#     "torch-einops-utils",
#     "tqdm",
# ]
# ///

import math
import fire
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Adam
from tqdm import tqdm
from termcolor import colored

from einops import einsum, rearrange
from einops.layers.torch import Rearrange

from robo_ttt import RoboTTT, MemoryKeyValueBind, TTTWrapper

# helpers

def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

def print_header(char = '-', length = 60):
    print(char * length)

# synthetic one-shot imitation data

def make_batch(batch_size, num_stages = 4, chunk_len = 4, device = None):
    kw = dict(device = device)
    angles = torch.rand(batch_size, num_stages, **kw) * (2. * math.pi)
    goals = torch.stack((angles.cos(), angles.sin()), dim = -1)

    # demo (phase 0) reveals waypoints; exec (phase 1) is aliased with targets hidden

    zeros = torch.zeros(batch_size, num_stages, 1, **kw)
    demo_obs = torch.cat((zeros, goals), dim = -1)
    exec_obs = torch.cat((torch.ones_like(zeros), torch.zeros_like(goals)), dim = -1)
    obs = torch.cat((demo_obs, exec_obs), dim = 1)

    ramp = torch.linspace(0.25, 1.0, chunk_len, **kw)
    exec_actions = einsum(goals, ramp, 'b t a, c -> b t c a')
    actions = torch.cat((torch.zeros_like(exec_actions), exec_actions), dim = 1)

    mask = torch.zeros(batch_size, num_stages, dtype = torch.bool, **kw)
    loss_mask = torch.cat((mask, ~mask), dim = 1)

    return obs, actions, loss_mask, goals

# single-step flow-matching policy (no cross-time attention)

class ToyFlowPolicy(nn.Module):
    def __init__(self, dim_obs = 3, dim = 32, chunk_len = 4, dim_action = 2, heads = 4):
        super().__init__()
        self.chunk_len = chunk_len
        self.dim_action = dim_action

        self.obs_proj = nn.Sequential(nn.Linear(dim_obs, dim), nn.GELU(), nn.Linear(dim, dim), Rearrange('b d -> b 1 d'))
        self.act_proj = nn.Linear(dim_action, dim)
        self.time_proj = nn.Sequential(Rearrange('b -> b 1'), nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim), Rearrange('b d -> b 1 d'))
        self.pos_emb = nn.Parameter(torch.randn(chunk_len + 1, dim) * 0.02)

        # layers.0 hooked by RoboTTT; layers.1 reads retrieved memory

        layer_kw = dict(d_model = dim, nhead = heads, dim_feedforward = dim * 2, batch_first = True, norm_first = True, dropout = 0.)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(**layer_kw) for _ in range(2)])
        self.out_head = nn.Sequential(nn.RMSNorm(dim), nn.Linear(dim, dim_action))

    def predict_vel(self, obs, noised_actions, time):
        obs_tok = self.obs_proj(obs)
        act_tok = self.act_proj(noised_actions) + self.time_proj(time)

        tokens = torch.cat((obs_tok, act_tok), dim = 1) + self.pos_emb
        for layer in self.layers:
            tokens = layer(tokens)

        return self.out_head(tokens[:, 1:])

    def forward(self, obs, actions, time = None, return_unreduced_loss = False):
        bt = obs.shape[0]
        time = default(time, torch.rand(bt, device = obs.device))

        noise = torch.randn_like(actions)
        noised = torch.lerp(noise, actions, rearrange(time, 'b -> b 1 1'))

        pred_vel = self.predict_vel(obs, noised, time)
        loss = F.mse_loss(pred_vel, actions - noise, reduction = 'none').mean(dim = (-1, -2))
        return loss if return_unreduced_loss else loss.mean()

    @torch.no_grad()
    def sample(self, obs, steps = 4):
        bt, device = obs.shape[0], obs.device
        x = torch.randn(bt, self.chunk_len, self.dim_action, device = device)
        times = torch.linspace(0., 1., steps + 1, device = device)[:-1]
        dt = 1. / steps

        for tau in times:
            x = x + dt * self.predict_vel(obs, x, tau.expand(bt))

        return x

# model

def build_model(
    dim = 32,
    chunk_len = 4,
    *,
    linear_memory = False,
    rotary_embed_qk = True,
    learned_forget = True,
    muon_update = False,
    freeze_fast_weights = False,
    all_tokens = False
):
    policy = ToyFlowPolicy(dim_obs = 3, dim = dim, chunk_len = chunk_len)

    memory_net = (
        nn.Linear(dim, dim)
        if linear_memory else
        nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
    )

    memory = MemoryKeyValueBind(
        dim,
        memory_net,
        rotary_embed_qk = rotary_embed_qk,
        learned_forget = learned_forget,
        muon_update = muon_update
    )

    if freeze_fast_weights:
        for name in ('learnable_lr', 'muon_learnable_lr'):
            if hasattr(memory, name):
                param = getattr(memory, name)
                param.data.fill_(-100.)
                param.requires_grad_(False)

    wrapper = TTTWrapper(dim, memory = memory, select_tokens_slice = None if all_tokens else slice(0, 1))

    return RoboTTT(
        policy,
        ttt_wrapper = wrapper,
        ttt_module_paths = ('layers.0',),
        batch_time_arg = 'obs',
        times_arg = 'time'
    )

# online rollout eval

@torch.no_grad()
def eval_rollout(model, num_stages = 4, chunk_len = 4, sample_steps = 4, eval_size = 256, tol = 0.35, seed = 999):
    model.eval()

    with torch.random.fork_rng():
        torch.manual_seed(seed)
        obs, actions, _, goals = make_batch(eval_size, num_stages = num_stages, chunk_len = chunk_len, device = model.device)
        fast_weights, preds = None, []

        for t, obs_t in enumerate(obs.unbind(dim = 1)):
            act_t, fast_weights = model.sample(obs = obs_t, steps = sample_steps, prev_fast_weights = fast_weights, return_fast_weights = True)
            if t >= num_stages:
                preds.append(act_t)

    preds = torch.stack(preds, dim = 1)
    mse = F.mse_loss(preds, actions[:, num_stages:]).item()
    per_stage_acc = ((preds[:, :, -1] - goals).norm(dim = -1) < tol).float().mean(dim = 0)
    return mse, per_stage_acc

# training

def train(
    seed = 42,
    dim = 32,
    num_stages = 4,
    chunk_len = 4,
    sample_steps = 4,
    batch_size = 32,
    num_batches = 400,
    lr = 3e-3,
    eval_every = 100,
    muon_update = False,
    all_tokens = False,
    single_run = False
):
    print('')
    print(colored('RoboTTT Sanity Check - One-Shot In-Context Imitation', 'cyan', attrs = ['bold']))
    print_header()
    print(f'Demo ({num_stages} steps, loss_mask=False) -> Aliased Exec ({num_stages} steps, loss_mask=True).')
    print(f'dim={dim}, stages={num_stages}, chunk_len={chunk_len}, sample_steps={sample_steps}, batches={num_batches}, muon={muon_update}')
    print_header()
    print('')

    conditions = [
        ('RoboTTT (MLP)',   dict()),
        ('TTT-Linear',      dict(linear_memory = True)),
        ('No RoPE',         dict(rotary_embed_qk = False)),
        ('No Fast Updates', dict(freeze_fast_weights = True)),
    ]

    if single_run:
        conditions = conditions[:1]

    results = dict()

    for label, cfg in conditions:
        torch.manual_seed(seed)

        model = build_model(dim = dim, chunk_len = chunk_len, muon_update = muon_update, all_tokens = all_tokens, **cfg)
        optim = Adam(model.parameters(), lr = lr)
        pbar = tqdm(range(num_batches), desc = f'{label:16s}')

        for i in pbar:
            model.train()

            obs, actions, loss_mask, _ = make_batch(batch_size, num_stages = num_stages, chunk_len = chunk_len)
            loss = model(obs = obs, actions = actions, loss_mask = loss_mask)
            loss.backward()

            if i % eval_every == 0:
                grad_norms = [p.grad.norm().item() for p in model.ttt_wrappers.parameters() if exists(p.grad)]
                avg_gnorm = sum(grad_norms) / max(len(grad_norms), 1)
                mse, stage_acc = eval_rollout(model, num_stages = num_stages, chunk_len = chunk_len, sample_steps = sample_steps, eval_size = 128)
                pbar.set_postfix(loss = f'{loss.item():.3f}', acc = f'{stage_acc.mean():.1%}')
                pbar.write(colored(f'  [Step {i:4d}] loss={loss.item():.4f} | rollout mse={mse:.4f} acc={stage_acc.mean():.1%} | ttt grad={avg_gnorm:.4f}', 'dark_grey'))

            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            optim.zero_grad()

        mse, stage_acc = eval_rollout(model, num_stages = num_stages, chunk_len = chunk_len, sample_steps = sample_steps)
        results[label] = (mse, stage_acc)

        stages_str = ' '.join(f'{a:.0%}' for a in stage_acc.tolist())
        pbar.write(colored(f'  Final rollout -> mse={mse:.4f} | mean acc={stage_acc.mean():.1%} | per-stage: [{stages_str}]', 'dark_grey'))

    # report

    print('')
    print_header()
    print(f'  {"Condition":18s} | {"MSE":>7s} | {"Acc":>6s} | Per-Stage Acc')
    print_header()
    for label, (mse, stage_acc) in results.items():
        stages_str = ' '.join(f'{a:4.0%}' for a in stage_acc.tolist())
        print(f'  {label:18s} | {mse:7.4f} | {stage_acc.mean():6.1%} | {stages_str}')
    print_header()

    if not single_run:
        full_acc = results['RoboTTT (MLP)'][1].mean().item()
        ctrl_acc = results['No Fast Updates'][1].mean().item()
        lin_acc = results['TTT-Linear'][1].mean().item()
        rope_acc = results['No RoPE'][1].mean().item()

        passed = (full_acc > 0.85) and (ctrl_acc < 0.18) and (full_acc - lin_acc > 0.15) and (full_acc - rope_acc > 0.30)
        msg = 'Sanity check passed: fast weights, nonlinear MLP, and RoPE all confirmed.' if passed else 'Sanity check did not show clear separation across all ablations.'
        print(colored(f'\n  {msg}', 'green' if passed else 'red', attrs = ['bold']))

if __name__ == '__main__':
    fire.Fire(train)
