import pytest

import torch
from torch import nn

param = pytest.mark.parametrize

def exists(t):
    return t is not None

@param('muon_update', [False, True])
@param('muon_param_names', [None, ('0.weight',)])
@param('learned_forget', [False, True])
@param('rotary_embed', [False, True])
@param('select_tokens_slice', [None, slice(1, None)])
def test_memory_key_value_bind(
    muon_update,
    muon_param_names,
    learned_forget,
    rotary_embed,
    select_tokens_slice
):
    from robo_ttt.robo_ttt import MemoryKeyValueBind, TTTWrapper

    dim = 16
    memory_network = nn.Sequential(
        nn.Linear(dim, 32),
        nn.GELU(),
        nn.Linear(32, dim)
    )

    memory = MemoryKeyValueBind(
        dim,
        memory_network,
        muon_update = muon_update,
        muon_param_names = muon_param_names,
        learned_forget = learned_forget,
        rotary_embed_qk = rotary_embed,
        select_tokens_slice = select_tokens_slice
    )

    tokens = torch.randn(2, 4, dim)

    # memory standalone

    output1, next_fast_weights1 = memory(tokens)
    assert output1.shape == (2, 4, dim)
    assert set(next_fast_weights1.keys()) == set(memory_network.state_dict().keys())

    output2, next_fast_weights2 = memory(tokens, prev_fast_weights = next_fast_weights1)
    assert output2.shape == (2, 4, dim)

    # ttt wrapper

    wrapper = TTTWrapper(dim, memory = memory)

    output1, next_fast_weights1, _ = wrapper(tokens)
    assert output1.shape == (2, 4, dim)
    assert next_fast_weights1.step == 1

    output2, next_fast_weights2, _ = wrapper(tokens, prev_fast_weights = next_fast_weights1)
    assert output2.shape == (2, 4, dim)
    assert next_fast_weights2.step == 2

    # multiple action chunks (with time dimension)

    multiple_chunks = torch.randn(2, 5, 4, dim)

    multi_output1, multi_next_fast_weights1, _ = wrapper(multiple_chunks)
    assert multi_output1.shape == (2, 5, 4, dim)
    assert multi_next_fast_weights1.step == 5

    multi_output2, multi_next_fast_weights2, _ = wrapper(multiple_chunks, prev_fast_weights = multi_next_fast_weights1)
    assert multi_output2.shape == (2, 5, 4, dim)
    assert multi_next_fast_weights2.step == 10

    # assert equivalence between sequential (one at a time) vs multi-chunk (all at once)

    seq_outputs = []
    curr_fast_weights = None

    for chunk in multiple_chunks.unbind(dim = 1):
        out_chunk, curr_fast_weights, _ = wrapper(chunk, prev_fast_weights = curr_fast_weights)
        seq_outputs.append(out_chunk)

    seq_outputs = torch.stack(seq_outputs, dim = 1)

    assert torch.allclose(multi_output1, seq_outputs, atol = 1e-5)

    assert multi_next_fast_weights1.step == curr_fast_weights.step == 5
    for k in multi_next_fast_weights1.fast_weights:
        assert torch.allclose(multi_next_fast_weights1.fast_weights[k], curr_fast_weights.fast_weights[k], atol = 1e-5)

def test_readme_basic_example():
    from robo_ttt import MemoryKeyValueBind, TTTWrapper

    memory_network = nn.Sequential(
        nn.Linear(512, 1024),
        nn.GELU(),
        nn.Linear(1024, 512)
    )

    memory = MemoryKeyValueBind(512, memory_network)
    ttt_wrapper = TTTWrapper(512, memory = memory)

    attended_action_chunks = torch.randn(2, 5, 4, 512)

    out, next_fast_weights, _ = ttt_wrapper(attended_action_chunks)

    assert out.shape == attended_action_chunks.shape

def test_readme_full_policy_example():
    from mimic_video import MimicVideo
    from robo_ttt import RoboTTT, MemoryKeyValueBind, TTTWrapper

    memory_network = nn.Sequential(
        nn.Linear(512, 1024),
        nn.GELU(),
        nn.Linear(1024, 512)
    )

    memory = MemoryKeyValueBind(512, memory_network)
    ttt_wrapper = TTTWrapper(512, memory = memory)

    policy = MimicVideo(
        dim = 512,
        dim_video_hidden = 512,
        depth = 2,
        dim_head = 64,
        heads = 8,
        dim_action = 4,
        dim_joint_state = 4
    )

    model = RoboTTT(
        policy,
        ttt_wrapper = ttt_wrapper,
        ttt_module_paths = ('to_action_tokens.0',),
        batch_time_arg = 'video_hiddens',
        expand_time_args = ('prompt_token_ids',),
        times_arg = 'time'
    )

    video_hiddens = torch.rand(2, 3, 5, 512)
    joint_state = torch.randn(2, 3, 4)
    actions = torch.randn(2, 3, 32, 4)
    prompt_token_ids = torch.tensor([[10, 20, 30, -1], [15, 25, -1, -1]])

    loss_mask = torch.tensor([[True, False, True], [False, True, True]])

    loss = model(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = video_hiddens,
        actions = actions,
        joint_state = joint_state,
        loss_mask = loss_mask
    )

    loss.backward()

    init_video_hiddens = torch.randn(2, 5, 512)
    init_joint_state = torch.randn(2, 4)

    actions_t1, fast_weights1 = model.sample(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = init_video_hiddens,
        joint_state = init_joint_state,
        steps = 4,
        batch_size = 2,
        auto_unsqueeze_time = True,
        return_fast_weights = True
    )

    assert actions_t1.shape == (2, 32, 4)
    assert len(fast_weights1) == 1

def test_sequence_action_forcing():
    from mimic_video import MimicVideo
    from robo_ttt.robo_ttt import RoboTTT, MemoryKeyValueBind, TTTWrapper, sample_action_times

    times = sample_action_times(6)
    assert times.shape == (6,)

    dim = 16
    memory_network = nn.Sequential(
        nn.Linear(dim, 32),
        nn.GELU(),
        nn.Linear(32, dim)
    )

    memory = MemoryKeyValueBind(dim, memory_network)
    wrapper = TTTWrapper(dim, memory = memory)

    vam_model = MimicVideo(
        dim = dim,
        dim_video_hidden = dim,
        depth = 2,
        dim_head = 8,
        heads = 2,
        dim_action = 4,
        dim_joint_state = 4
    )

    model = RoboTTT(
        vam_model,
        ttt_wrapper = wrapper,
        ttt_module_paths = ('to_action_tokens.0',),
        batch_time_arg = 'video_hiddens',
        expand_time_args = ('prompt_token_ids',)
    )

    video_hiddens = torch.rand(2, 3, 5, dim)
    joint_state = torch.randn(2, 3, 4)
    actions = torch.randn(2, 3, 32, 4)
    prompt_token_ids = torch.tensor([[10, 20, 30, -1], [15, 25, -1, -1]])

    loss = model(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = video_hiddens,
        actions = actions,
        joint_state = joint_state,
        return_unreduced_loss = True
    )

    assert loss.shape == (2, 3)

@param('has_loss_mask', [False, True])
def test_robo_ttt_loss_mask(has_loss_mask):
    from mimic_video import MimicVideo
    from robo_ttt.robo_ttt import RoboTTT, MemoryKeyValueBind, TTTWrapper

    dim = 16
    memory_network = nn.Sequential(
        nn.Linear(dim, 32),
        nn.GELU(),
        nn.Linear(32, dim)
    )

    memory = MemoryKeyValueBind(dim, memory_network)
    wrapper = TTTWrapper(dim, memory = memory)

    vam_model = MimicVideo(
        dim = dim,
        dim_video_hidden = dim,
        depth = 2,
        dim_head = 8,
        heads = 2,
        dim_action = 4,
        dim_joint_state = 4
    )

    model = RoboTTT(
        vam_model,
        ttt_wrapper = wrapper,
        ttt_module_paths = ('to_action_tokens.0',),
        batch_time_arg = 'video_hiddens',
        expand_time_args = ('prompt_token_ids',)
    )

    video_hiddens = torch.rand(2, 3, 5, dim)
    joint_state = torch.randn(2, 3, 4)
    actions = torch.randn(2, 3, 32, 4)
    prompt_token_ids = torch.tensor([[10, 20, 30, -1], [15, 25, -1, -1]])

    loss_mask = torch.tensor([[True, False, True], [False, True, True]]) if has_loss_mask else None

    loss = model(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = video_hiddens,
        actions = actions,
        joint_state = joint_state,
        return_unreduced_loss = True,
        loss_mask = loss_mask
    )

    if has_loss_mask:
        assert loss.ndim == 0
    else:
        assert loss.shape == (2, 3)

@param('use_prompt_token_ids', [False, True])
@param('rotary_embed', [False, True])
def test_robo_ttt_time_sequence_equivalence(use_prompt_token_ids, rotary_embed):
    from robo_ttt.robo_ttt import RoboTTT, MemoryKeyValueBind, TTTWrapper

    dim = 16
    memory_network = nn.Sequential(
        nn.Linear(dim, 32),
        nn.GELU(),
        nn.Linear(32, dim)
    )

    memory = MemoryKeyValueBind(dim, memory_network, rotary_embed_qk = rotary_embed)
    wrapper = TTTWrapper(dim, memory = memory)

    class ToyPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.to_action_tokens = nn.Linear(dim, dim)
            self.prompt_embed = nn.Embedding(64, dim, padding_idx = 0)

        def forward(self, prompt_token_ids, video_hiddens, time = None, return_unreduced_loss = False):

            prompt_emb = self.prompt_embed(prompt_token_ids).mean(dim = -2) if use_prompt_token_ids else None

            out = self.to_action_tokens(video_hiddens)

            if exists(prompt_emb):
                out = out + prompt_emb[:, None, :]

            return (out ** 2).mean(dim = -1)

    model = RoboTTT(
        ToyPolicy(),
        ttt_wrapper = wrapper,
        ttt_module_paths = ('to_action_tokens',),
        batch_time_arg = 'video_hiddens',
        expand_time_args = ('prompt_token_ids',),
        times_arg = 'time'
    )

    # full sequence of t = 5 timesteps (b = 2, t = 5)

    video_hiddens = torch.rand(2, 5, 5, dim)
    prompt_token_ids = torch.tensor([[10, 20, 30, 0], [15, 25, 0, 0]])
    time = torch.rand(2, 5)

    # 1. process full sequence all at once (t = 5)

    torch.manual_seed(42)

    out_full, next_fast_weights_full = model(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = video_hiddens,
        time = time,
        return_unreduced_loss = True,
        return_fast_weights = True
    )

    # 2. process chunk 1 (t = 2 timesteps)

    torch.manual_seed(42)

    out_chunk1, next_fast_weights_chunk1 = model(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = video_hiddens[:, :2],
        time = time[:, :2],
        return_unreduced_loss = True,
        return_fast_weights = True
    )

    # 3. process chunk 2 (t = 3 timesteps) passing prev_fast_weights = next_fast_weights_chunk1

    out_chunk2, next_fast_weights_chunk2 = model(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = video_hiddens[:, 2:],
        time = time[:, 2:],
        prev_fast_weights = next_fast_weights_chunk1,
        return_unreduced_loss = True,
        return_fast_weights = True
    )

    out_seq = torch.cat((out_chunk1, out_chunk2), dim = 1)

    # output equivalence

    assert torch.allclose(out_full, out_seq, atol = 1e-5)

    # fast weights equivalence across all hooked ttt layers

    assert len(next_fast_weights_full) == len(next_fast_weights_chunk2) == 1

    for layer_mem_full, layer_mem_chunk2 in zip(next_fast_weights_full, next_fast_weights_chunk2):
        assert layer_mem_full.step == layer_mem_chunk2.step == 5
        for k in layer_mem_full.fast_weights:
            assert torch.allclose(layer_mem_full.fast_weights[k], layer_mem_chunk2.fast_weights[k], atol = 1e-5)

def test_robo_ttt_sample():
    from mimic_video import MimicVideo
    from robo_ttt.robo_ttt import RoboTTT, MemoryKeyValueBind, TTTWrapper

    dim = 16
    memory = MemoryKeyValueBind(dim, nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, dim)))
    wrapper = TTTWrapper(dim, memory = memory)

    vam_model = MimicVideo(
        dim = dim,
        dim_video_hidden = dim,
        depth = 2,
        dim_head = 8,
        heads = 2,
        dim_action = 4,
        dim_joint_state = 4
    )

    model = RoboTTT(
        vam_model,
        ttt_wrapper = wrapper,
        ttt_module_paths = ('to_action_tokens.0',),
        batch_time_arg = 'video_hiddens',
        expand_time_args = ('prompt_token_ids',)
    )

    prompt_token_ids = torch.tensor([[10, 20, 30, -1], [15, 25, -1, -1]])
    obs_t1_hiddens = torch.randn(2, 5, dim)
    obs_t1_joint = torch.randn(2, 4)

    # step 1: timestep 1 observation rollout

    actions_t1, fast_weights1 = model.sample(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = obs_t1_hiddens,
        joint_state = obs_t1_joint,
        steps = 2,
        batch_size = 2,
        return_fast_weights = True
    )

    assert actions_t1.shape == (2, 32, 4)
    assert len(fast_weights1) == 1

    # step 2: timestep 2 observation rollout passing prior fast weights fast_weights1

    obs_t2_hiddens = torch.randn(2, 5, dim)
    obs_t2_joint = torch.randn(2, 4)

    actions_t2, fast_weights2 = model.sample(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = obs_t2_hiddens,
        joint_state = obs_t2_joint,
        steps = 2,
        batch_size = 2,
        prev_fast_weights = fast_weights1,
        return_fast_weights = True
    )

    assert actions_t2.shape == (2, 32, 4)
    assert len(fast_weights2) == 1

def test_multistep_denoising_sample():
    from mimic_video import MimicVideo
    from robo_ttt.robo_ttt import RoboTTT, MemoryKeyValueBind, TTTWrapper

    dim = 16
    memory = MemoryKeyValueBind(dim, nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, dim)))
    wrapper = TTTWrapper(dim, memory = memory)

    vam_model = MimicVideo(
        dim = dim,
        dim_video_hidden = dim,
        depth = 2,
        dim_head = 8,
        heads = 2,
        dim_action = 4,
        dim_joint_state = 4
    )

    model = RoboTTT(
        vam_model,
        ttt_wrapper = wrapper,
        ttt_module_paths = ('to_action_tokens.0',),
        batch_time_arg = 'video_hiddens',
        expand_time_args = ('prompt_token_ids',)
    )

    prompt_token_ids = torch.tensor([[10, 20, 30, -1], [15, 25, -1, -1]])
    video_hiddens = torch.randn(2, 5, dim)
    joint_state = torch.randn(2, 4)

    actions, fast_weights = model.sample(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = video_hiddens,
        joint_state = joint_state,
        steps = 4,
        batch_size = 2,
        return_fast_weights = True
    )

    assert actions.shape == (2, 32, 4)
    assert len(fast_weights) == 1
    assert fast_weights[0].step == 1

    _, fast_weights2 = model.sample(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = video_hiddens,
        joint_state = joint_state,
        steps = 4,
        batch_size = 2,
        prev_fast_weights = fast_weights,
        return_fast_weights = True
    )
    assert fast_weights2[0].step == 2

def test_pi_zero_robo_ttt():
    from pi_zero_pytorch import PiZero
    from robo_ttt.robo_ttt import RoboTTT, MemoryKeyValueBind, TTTWrapper

    dim = 16
    num_tokens = 64
    dim_action_input = 4
    dim_joint_state = 4
    dim_action = 4

    base_pizero = PiZero(
        dim = dim,
        num_tokens = num_tokens,
        dim_action_input = dim_action_input,
        dim_joint_state = dim_joint_state,
        dim_action = dim_action,
        depth = 2,
        dim_head = 8,
        heads = 2
    )

    memory = MemoryKeyValueBind(dim, nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, dim)))
    wrapper = TTTWrapper(dim, memory = memory)

    model = RoboTTT(
        base_pizero,
        ttt_wrapper = wrapper,
        ttt_module_paths = ('layers.0.1',),
        batch_time_arg = 'visual_tokens',
        expand_time_args = ('token_ids',),
        omit_time_args = ('token_ids',),
        times_arg = 'times'
    )

    # forward loss over sequence t = 3

    visual_tokens = torch.randn(2, 3, 4, 16)
    token_ids = torch.randint(0, 64, (2, 4))
    joint_state = torch.randn(2, 3, dim_joint_state)
    actions = torch.randn(2, 3, 4, dim_action)

    loss, fast_weights = model(
        images = None,
        visual_tokens = visual_tokens,
        token_ids = token_ids,
        joint_state = joint_state,
        actions = actions,
        return_fast_weights = True
    )

    assert exists(loss)
    assert len(fast_weights) == 1

@param('auto_unsqueeze_time', [False, True])
def test_sample_auto_unsqueeze_time(auto_unsqueeze_time):
    from mimic_video import MimicVideo
    from robo_ttt import RoboTTT, MemoryKeyValueBind, TTTWrapper

    dim = 16
    memory_network = nn.Sequential(
        nn.Linear(dim, 32),
        nn.GELU(),
        nn.Linear(32, dim)
    )

    memory = MemoryKeyValueBind(dim, memory_network)
    ttt_wrapper = TTTWrapper(dim, memory = memory)

    policy = MimicVideo(
        dim = dim,
        dim_video_hidden = dim,
        depth = 2,
        dim_head = 8,
        heads = 2,
        dim_action = 4,
        dim_joint_state = 4
    )

    model = RoboTTT(
        policy,
        ttt_wrapper = ttt_wrapper,
        ttt_module_paths = ('to_action_tokens.0',),
        batch_time_arg = 'video_hiddens',
        expand_time_args = ('prompt_token_ids',),
        times_arg = 'time'
    )

    prompt_token_ids = torch.tensor([[10, 20, 30, -1], [15, 25, -1, -1]])

    if auto_unsqueeze_time:
        obs_video_hiddens = torch.randn(2, 5, dim)
        obs_joint_state = torch.randn(2, 4)

        actions_out, fast_weights = model.sample(
            prompt_token_ids = prompt_token_ids,
            video_hiddens = obs_video_hiddens,
            joint_state = obs_joint_state,
            steps = 2,
            batch_size = 2,
            auto_unsqueeze_time = True,
            return_fast_weights = True
        )

        assert actions_out.shape == (2, 32, 4)
    else:
        obs_video_hiddens = torch.randn(2, 1, 5, dim)
        obs_joint_state = torch.randn(2, 1, 4)

        actions_out, fast_weights = model.sample(
            prompt_token_ids = prompt_token_ids,
            video_hiddens = obs_video_hiddens,
            joint_state = obs_joint_state,
            steps = 2,
            batch_size = 2,
            auto_unsqueeze_time = False,
            return_fast_weights = True
        )

        assert actions_out.shape == (2, 1, 32, 4)

    assert len(fast_weights) == 1

def test_custom_wrapper_lstm():
    from einops import rearrange
    from torch_einops_utils import pack_with_inverse
    from mimic_video import MimicVideo
    from robo_ttt.robo_ttt import RoboTTT, Memory, normalize_memory

    class CustomLSTMTTTWrapper(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.lstm = nn.LSTM(dim, dim, batch_first = True)

        def forward(self, action_chunks, prev_fast_weights = None):
            curr_memory = normalize_memory(prev_fast_weights)

            action_chunks, unpack_time = pack_with_inverse(action_chunks, 'b * n d')
            b, t, n, d = action_chunks.shape

            x = rearrange(action_chunks, 'b t n d -> b (t n) d')

            out, next_fast_weights = self.lstm(x, curr_memory.fast_weights)

            out = rearrange(out, 'b (t n) d -> b t n d', t = t, n = n)
            return unpack_time(out), Memory(next_fast_weights, curr_memory.step + t), None

    dim = 16
    custom_wrapper = CustomLSTMTTTWrapper(dim)

    policy = MimicVideo(
        dim = dim,
        dim_video_hidden = dim,
        depth = 2,
        dim_head = 8,
        heads = 2,
        dim_action = 4,
        dim_joint_state = 4
    )

    model = RoboTTT(
        policy,
        ttt_wrapper = custom_wrapper,
        ttt_module_paths = ('to_action_tokens.0',),
        batch_time_arg = 'video_hiddens',
        expand_time_args = ('prompt_token_ids',),
        times_arg = 'time'
    )

    video_hiddens = torch.rand(2, 3, 5, dim)
    joint_state = torch.randn(2, 3, 4)
    actions = torch.randn(2, 3, 32, 4)
    prompt_token_ids = torch.tensor([[10, 20, 30, -1], [15, 25, -1, -1]])

    loss, fast_weights = model(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = video_hiddens,
        actions = actions,
        joint_state = joint_state,
        return_fast_weights = True
    )

    loss.sum().backward()

    obs_hiddens = torch.randn(2, 5, dim)
    obs_joint = torch.randn(2, 4)

    actions_t1, fast_weights1 = model.sample(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = obs_hiddens,
        joint_state = obs_joint,
        steps = 2,
        batch_size = 2,
        auto_unsqueeze_time = True,
        return_fast_weights = True
    )

    actions_t2, fast_weights2 = model.sample(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = obs_hiddens,
        joint_state = obs_joint,
        steps = 2,
        batch_size = 2,
        prev_fast_weights = fast_weights1,
        auto_unsqueeze_time = True,
        return_fast_weights = True
    )

    assert actions_t1.shape == (2, 32, 4)
    assert actions_t2.shape == (2, 32, 4)
    assert len(fast_weights1) == 1 and len(fast_weights2) == 1

def test_finetune_parameters():
    from mimic_video import MimicVideo
    from robo_ttt import RoboTTT, MemoryKeyValueBind, TTTWrapper

    dim = 16
    memory_network = nn.Sequential(
        nn.Linear(dim, 32),
        nn.GELU(),
        nn.Linear(32, dim)
    )

    memory = MemoryKeyValueBind(dim, memory_network)
    ttt_wrapper = TTTWrapper(dim, memory = memory)

    policy = MimicVideo(
        dim = dim,
        dim_video_hidden = dim,
        depth = 2,
        dim_head = 8,
        heads = 2,
        dim_action = 4,
        dim_joint_state = 4
    )

    model = RoboTTT(
        policy,
        ttt_wrapper = ttt_wrapper,
        ttt_module_paths = ('to_action_tokens.0',),
        batch_time_arg = 'video_hiddens',
        expand_time_args = ('prompt_token_ids',),
        times_arg = 'time'
    )

    finetune_params = list(model.finetune_parameters())
    ttt_wrapper_params = list(model.ttt_wrappers.parameters())
    policy_params = list(policy.parameters())

    assert len(finetune_params) > 0
    assert set(finetune_params) == set(ttt_wrapper_params)
    assert not any(p in set(policy_params) for p in finetune_params)

def test_fwpkm_memory_e2e():
    from fast_weight_product_key_memory import fwPKM
    from mimic_video import MimicVideo
    from robo_ttt import RoboTTT, MemoryKeyValueBind, fwPKMWrapper, TTTWrapper

    dim = 16
    policy = MimicVideo(
        dim = dim,
        dim_video_hidden = dim,
        depth = 5,
        dim_head = 8,
        heads = 2,
        dim_action = 4,
        dim_joint_state = 4
    )

    # 4 MLPs (index 0) and 1 fwPKM in the middle (index 1)
    mlp_memory = MemoryKeyValueBind(dim, nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, dim)))
    mlp_wrapper = TTTWrapper(dim, memory = mlp_memory)

    pkm = fwPKM(dim = dim, num_memories = 16 * 16, dim_queries_keys = 16, dim_values = 16)
    fwpkm_memory = fwPKMWrapper(pkm)
    fwpkm_wrapper = TTTWrapper(dim, memory = fwpkm_memory, select_tokens_slice = slice(1, None))

    ttt_module_paths = [
        (0, 'layers.0.2'),
        (0, 'layers.1.2'),
        (1, 'layers.2.2'),
        (0, 'layers.3.2'),
        (0, 'layers.4.2')
    ]

    model = RoboTTT(
        policy,
        ttt_wrapper = (mlp_wrapper, fwpkm_wrapper),
        ttt_module_paths = ttt_module_paths,
        batch_time_arg = 'video_hiddens',
        expand_time_args = ('prompt_token_ids',),
        times_arg = 'time'
    )

    video_hiddens = torch.rand(2, 3, 5, dim)
    joint_state = torch.randn(2, 3, 4)
    actions = torch.randn(2, 3, 32, 4)
    prompt_token_ids = torch.tensor([[10, 20, 30, -1], [15, 25, -1, -1]])

    loss, fast_weights = model(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = video_hiddens,
        actions = actions,
        joint_state = joint_state,
        return_unreduced_loss = True,
        return_fast_weights = True
    )

    assert loss.shape == (2, 3)
    assert len(fast_weights) == 5

    # 4 MLPs and 1 fwPKM in the middle (layer 2)
    assert 'memory_values' not in fast_weights[0].fast_weights
    assert 'memory_values' not in fast_weights[1].fast_weights
    assert 'memory_values' in fast_weights[2].fast_weights
    assert 'memory_values' not in fast_weights[3].fast_weights
    assert 'memory_values' not in fast_weights[4].fast_weights

    loss.sum().backward()

    # sample / rollout test
    obs_hiddens = torch.randn(2, 5, dim)
    obs_joint = torch.randn(2, 4)

    actions_t1, fast_weights1 = model.sample(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = obs_hiddens,
        joint_state = obs_joint,
        steps = 2,
        batch_size = 2,
        auto_unsqueeze_time = True,
        return_fast_weights = True
    )

    assert actions_t1.shape == (2, 32, 4)
    assert len(fast_weights1) == 5
    assert fast_weights1[2].step == 1

def test_fwa_memory_e2e():
    from fast_weight_attention import FastWeightAttention
    from mimic_video import MimicVideo
    from robo_ttt import RoboTTT, MemoryKeyValueBind, fWAWrapper, TTTWrapper

    dim = 16
    policy = MimicVideo(
        dim = dim,
        dim_video_hidden = dim,
        depth = 5,
        dim_head = 8,
        heads = 2,
        dim_action = 4,
        dim_joint_state = 4
    )

    # 4 MLPs (index 0) and 1 fwa in the middle (index 1)
    mlp_memory = MemoryKeyValueBind(dim, nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, dim)))
    mlp_wrapper = TTTWrapper(dim, memory = mlp_memory)

    fwa = FastWeightAttention(dim = dim, dim_head = 8, heads = 2, causal = True)
    fwa_memory = fWAWrapper(fwa)
    fwa_wrapper = TTTWrapper(dim, memory = fwa_memory, select_tokens_slice = slice(1, None))

    ttt_module_paths = [
        (0, 'layers.0.2'),
        (0, 'layers.1.2'),
        (1, 'layers.2.2'),
        (0, 'layers.3.2'),
        (0, 'layers.4.2')
    ]

    model = RoboTTT(
        policy,
        ttt_wrapper = (mlp_wrapper, fwa_wrapper),
        ttt_module_paths = ttt_module_paths,
        batch_time_arg = 'video_hiddens',
        expand_time_args = ('prompt_token_ids',),
        times_arg = 'time'
    )

    video_hiddens = torch.rand(2, 3, 5, dim)
    joint_state = torch.randn(2, 3, 4)
    actions = torch.randn(2, 3, 32, 4)
    prompt_token_ids = torch.tensor([[10, 20, 30, -1], [15, 25, -1, -1]])

    loss, fast_weights = model(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = video_hiddens,
        actions = actions,
        joint_state = joint_state,
        return_unreduced_loss = True,
        return_fast_weights = True
    )

    assert loss.shape == (2, 3)
    assert len(fast_weights) == 5

    # 4 MLPs and 1 fwa in the middle (layer 2)
    assert 'wq' not in fast_weights[0].fast_weights
    assert 'wq' not in fast_weights[1].fast_weights
    assert 'wq' in fast_weights[2].fast_weights
    assert 'wq' not in fast_weights[3].fast_weights
    assert 'wq' not in fast_weights[4].fast_weights

    loss.sum().backward()

    # sample / rollout test
    obs_hiddens = torch.randn(2, 5, dim)
    obs_joint = torch.randn(2, 4)

    actions_t1, fast_weights1 = model.sample(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = obs_hiddens,
        joint_state = obs_joint,
        steps = 2,
        batch_size = 2,
        auto_unsqueeze_time = True,
        return_fast_weights = True
    )

    assert actions_t1.shape == (2, 32, 4)
    assert len(fast_weights1) == 5
    assert fast_weights1[2].step == 1

@param('state_arg', ['video_hiddens', 'joint_state'])
@param('slice_tokens', [False, True])
def test_next_latent_forward_dynamics(state_arg, slice_tokens):
    from mimic_video import MimicVideo
    from robo_ttt import RoboTTT, MemoryKeyValueBind, TTTWrapper

    dim = 32
    dim_state = 4 if state_arg == 'joint_state' else None
    predictor_kwargs = dict(eps = 1e-7)

    if slice_tokens:
        predictor_kwargs.update(
            action_tokens_slice = slice(0, 16),
            state_tokens_slice = slice(0, 2) if state_arg == 'video_hiddens' else None
        )

    memory = MemoryKeyValueBind(dim, nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, dim)))
    ttt_wrapper = TTTWrapper(dim, memory = memory)

    policy = MimicVideo(
        dim = dim,
        dim_video_hidden = dim,
        depth = 2,
        dim_head = 8,
        heads = 2,
        dim_action = 4,
        dim_joint_state = 4
    )

    model = RoboTTT(
        policy,
        ttt_wrapper = ttt_wrapper,
        ttt_module_paths = ('to_action_tokens.0',),
        batch_time_arg = 'video_hiddens',
        expand_time_args = ('prompt_token_ids',),
        times_arg = 'time',
        predict_next_latent = True,
        next_latent_predictor_kwargs = predictor_kwargs,
        state_arg = state_arg,
        dim_state = dim_state
    )

    video_hiddens = torch.rand(2, 3, 5, dim)
    joint_state = torch.randn(2, 3, 4)
    actions = torch.randn(2, 3, 32, 4)
    prompt_token_ids = torch.tensor([[10, 20, 30, -1], [15, 25, -1, -1]])

    loss = model(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = video_hiddens,
        actions = actions,
        joint_state = joint_state
    )

    assert loss.shape == (2, 3)
    loss.sum().backward()

    # finetune parameters

    assert len(list(model.finetune_parameters())) > 0

    # sample

    init_video_hiddens = torch.randn(2, 5, dim)
    init_joint_state = torch.randn(2, 4)

    actions_t1, fast_weights1, pred_next_latent = model.sample(
        prompt_token_ids = prompt_token_ids,
        video_hiddens = init_video_hiddens,
        joint_state = init_joint_state,
        steps = 2,
        batch_size = 2,
        return_fast_weights = True,
        return_pred_next_latent = True
    )

    assert actions_t1.shape == (2, 32, 4)
    assert len(fast_weights1) == 1
    assert pred_next_latent.shape == (2, dim_state if exists(dim_state) else dim)

def test_learnable_lr_inv_softplus_init():
    import torch.nn.functional as F
    from robo_ttt import MemoryKeyValueBind

    dim = 16
    mem_net = nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, dim))
    memory = MemoryKeyValueBind(dim, mem_net, muon_update = True, init_lr = 1e-2, init_muon_lr = 1e-1)

    assert torch.allclose(F.softplus(memory.learnable_lr), torch.tensor(1e-2), atol = 1e-5)
    assert torch.allclose(F.softplus(memory.muon_learnable_lr), torch.tensor(1e-1), atol = 1e-5)

def test_robo_ttt_identity_at_zero_layerscale():
    from robo_ttt import RoboTTT, MemoryKeyValueBind, TTTWrapper

    dim = 16
    memory = MemoryKeyValueBind(dim, nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, dim)))
    wrapper = TTTWrapper(dim, memory = memory)
    wrapper.memory_out_layerscale.data.zero_()

    class ToyPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(dim, dim)

        def forward(self, obs, time = None, return_unreduced_loss = False):
            return self.layer(obs).mean(dim = (-1, -2))

    policy = ToyPolicy()
    model = RoboTTT(
        policy,
        ttt_wrapper = wrapper,
        ttt_module_paths = ('layer',),
        batch_time_arg = 'obs',
        times_arg = 'time'
    )

    obs = torch.randn(2, 3, 4, dim)
    out_ttt = model(obs = obs)
    out_base = policy(obs = obs.reshape(6, 4, dim)).reshape(2, 3)

    assert torch.allclose(out_ttt, out_base, atol = 1e-6)

def test_readme_pi_zero_example():
    from pi_zero_pytorch import π0
    from robo_ttt import RoboTTT, MemoryKeyValueBind, TTTWrapper

    dim = 32
    memory = MemoryKeyValueBind(
        dim,
        nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, dim))
    )
    ttt_wrapper = TTTWrapper(dim, memory = memory)

    policy = π0(
        dim = dim,
        num_tokens = 128,
        dim_action_input = 6,
        dim_joint_state = 12,
        depth = 2,
        dim_head = 8,
        heads = 4
    )

    model = RoboTTT(
        policy,
        ttt_wrapper = ttt_wrapper,
        ttt_module_paths = ('layers.0.2', 'layers.1.2'),
        batch_time_arg = 0,
        expand_time_args = (1,),
        times_arg = 'times'
    )

    vision = torch.randn(2, 3, 8, dim)
    commands = torch.randint(0, 128, (2, 8))
    joint_state = torch.randn(2, 3, 12)
    actions = torch.randn(2, 3, 16, 6)
    loss_mask = torch.tensor([[True, False, True], [False, True, True]])

    loss, _ = model(vision, commands, joint_state, actions, loss_mask = loss_mask)
    assert loss.ndim == 0
    loss.backward()

    obs_vision = torch.randn(2, 8, dim)
    obs_joint_state = torch.randn(2, 12)

    sampled_actions1, fast_weights1 = model.sample(
        obs_vision,
        commands,
        obs_joint_state,
        trajectory_length = 16,
        steps = 3,
        show_pbar = False,
        return_fast_weights = True
    )

    assert sampled_actions1.shape == (2, 16, 6)
    assert len(fast_weights1) == 2
    assert all(fw.step == 1 for fw in fast_weights1)

    sampled_actions2, fast_weights2 = model.sample(
        obs_vision,
        commands,
        obs_joint_state,
        trajectory_length = 16,
        steps = 3,
        show_pbar = False,
        prev_fast_weights = fast_weights1,
        return_fast_weights = True
    )

    assert sampled_actions2.shape == (2, 16, 6)
    assert all(fw.step == 2 for fw in fast_weights2)

def test_pi_zero_value_expert_qgf_and_kwargs():
    from pi_zero_pytorch import π0
    from robo_ttt import RoboTTT, MemoryKeyValueBind, TTTWrapper

    dim = 32
    policy = π0(
        dim = dim,
        num_tokens = 64,
        dim_action_input = 4,
        dim_joint_state = 6,
        depth = 2,
        dim_head = 8,
        heads = 4,
        has_value_expert = True
    )

    memory = MemoryKeyValueBind(dim, nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, dim)))
    wrapper = TTTWrapper(dim, memory = memory)

    model = RoboTTT(
        policy,
        ttt_wrapper = wrapper,
        ttt_module_paths = ('layers.0.2', 'layers.1.2'),
        batch_time_arg = 'images',
        expand_time_args = ('token_ids',),
        times_arg = 'times'
    )

    vision = torch.randn(2, 3, 8, dim)
    commands = torch.randint(0, 64, (2, 8))
    joint_state = torch.randn(2, 3, 6)
    actions = torch.randn(2, 3, 8, 4)
    returns = torch.rand(2, 3) * -1.
    loss_mask = torch.ones(2, 3, dtype = torch.bool)

    (loss, _), fw = model(
        images = vision,
        token_ids = commands,
        joint_state = joint_state,
        actions = actions,
        returns = returns,
        loss_mask = loss_mask,
        return_fast_weights = True
    )

    loss.backward()
    assert all(m.step == 3 for m in fw)

    # sample using forward-style keyword `joint_state` + 0D advantage_quantiles tensor + QGF

    sampled, fw1 = model.sample(
        images = vision[:, 0],
        token_ids = commands,
        joint_state = joint_state[:, 0],
        trajectory_length = 8,
        advantage_quantiles = torch.tensor(0.9),
        qgf_scale = 0.05,
        steps = 3,
        show_pbar = False,
        return_fast_weights = True
    )

    assert sampled.shape == (2, 8, 4)
    assert all(m.step == 1 for m in fw1)

def test_pi_zero_xm_candidates_and_pi05_dim_action():
    from pi_zero_pytorch import π0
    from robo_ttt import RoboTTT, MemoryKeyValueBind, TTTWrapper

    dim = 32
    dim_action = 16

    policy = π0(
        dim = dim,
        dim_action = dim_action,
        num_tokens = 64,
        dim_action_input = 4,
        dim_joint_state = 6,
        depth = 2,
        dim_head = 8,
        heads = 4,
        pi05 = True,
        xm_candidates = 3
    )

    memory = MemoryKeyValueBind(dim_action, nn.Sequential(nn.Linear(dim_action, 32), nn.GELU(), nn.Linear(32, dim_action)))
    wrapper = TTTWrapper(dim_action, memory = memory)

    model = RoboTTT(
        policy,
        ttt_wrapper = wrapper,
        ttt_module_paths = ('layers.0.2', 'layers.1.2'),
        batch_time_arg = 0,
        expand_time_args = (1,),
        times_arg = 'times',
        predict_next_latent = True,
        state_arg = 0,
        dim_state = dim
    )

    vision = torch.randn(2, 3, 8, dim)
    commands = torch.randint(0, 64, (2, 8))
    joint_state = torch.randn(2, 3, 6)
    actions = torch.randn(2, 3, 8, 4)
    loss_mask = torch.ones(2, 3, dtype = torch.bool)

    (loss, _), fw = model(vision, commands, joint_state, actions, loss_mask = loss_mask, return_fast_weights = True)
    loss.backward()

    # ensure fast weights keep batch size 2 (not corrupted by xm_candidates expansion)
    assert all(v.shape[0] == 2 for m in fw for v in m.fast_weights.values())

    # chaining fast weights into sample must succeed
    sampled, fw_next, pred_nl = model.sample(
        vision[:, 0],
        commands,
        joint_state[:, 0],
        trajectory_length = 8,
        steps = 3,
        show_pbar = False,
        prev_fast_weights = fw,
        return_fast_weights = True,
        return_pred_next_latent = True
    )

    assert sampled.shape == (2, 8, 4)
    assert pred_nl.shape == (2, dim)
    assert all(m.step == 4 for m in fw_next)

def test_no_unused_template_wrapper_parameters():
    from robo_ttt import RoboTTT, MemoryKeyValueBind, TTTWrapper

    dim = 16
    memory = MemoryKeyValueBind(dim, nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, dim)))
    wrapper = TTTWrapper(dim, memory = memory)

    class ToyPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(dim, dim)

        def forward(self, obs, time = None, return_unreduced_loss = False):
            return (self.layer(obs) ** 2).mean(dim = (-1, -2))

    policy = ToyPolicy()
    model = RoboTTT(
        policy,
        ttt_wrapper = wrapper,
        ttt_module_paths = ('layer',),
        batch_time_arg = 'obs',
        times_arg = 'time'
    )

    assert set(model.parameters()) == set(policy.parameters()) | set(model.ttt_wrappers.parameters())

    loss = model(obs = torch.randn(2, 3, 4, dim), loss_mask = torch.ones(2, 3, dtype = torch.bool))
    loss.backward()

    assert all(exists(p.grad) for p in model.parameters() if p.requires_grad)

def test_forget_gate_with_muon_update():
    from robo_ttt import MemoryKeyValueBind, TTTWrapper

    dim = 16
    mem_net = nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, dim))
    memory = MemoryKeyValueBind(dim, mem_net, muon_update = True, learned_forget = True)
    wrapper = TTTWrapper(dim, memory = memory)

    chunks = torch.randn(2, 4, 4, dim)
    out, _, _ = wrapper(chunks)
    out.pow(2).mean().backward()

    forget_grads = [p.grad for p in memory.to_forget_gate.parameters()]
    assert all(exists(g) and g.abs().sum() > 0 for g in forget_grads)

def test_fwpkm_updates_memories_across_chunks():
    from fast_weight_product_key_memory import fwPKM
    from robo_ttt import fwPKMWrapper, TTTWrapper

    dim = 16
    pkm = fwPKM(dim = dim, chunk_size = 8, num_memories = 16 * 16, dim_queries_keys = 16, dim_values = 16)
    wrapper = TTTWrapper(dim, memory = fwPKMWrapper(pkm))

    # 3 timesteps x 4 tokens = 12 tokens > chunk_size (8), so fwPKM must store into memory_values
    chunks = torch.randn(2, 3, 4, dim)
    out_multi, fw_multi, _ = wrapper(chunks)

    assert fw_multi.fast_weights['memory_values'].abs().sum() > 0
    assert fw_multi.fast_weights['token_count'] == 12

    # verify sequential equivalence
    seq_outs = []
    curr_fw = None
    for chunk in chunks.unbind(dim = 1):
        out_t, curr_fw, _ = wrapper(chunk, prev_fast_weights = curr_fw)
        seq_outs.append(out_t)

    assert torch.allclose(out_multi, torch.stack(seq_outs, dim = 1), atol = 1e-5)

def test_fwa_wrapper_delta_fast_weights():
    from fast_weight_attention import FastWeightAttention
    from robo_ttt import fWAWrapper, TTTWrapper

    dim = 16
    fwa = FastWeightAttention(dim = dim, dim_head = 8, heads = 2, causal = True)
    wrapper = TTTWrapper(dim, memory = fWAWrapper(fwa, use_delta_fast_weights = True))

    chunks = torch.randn(2, 3, 4, dim)
    out, fw, _ = wrapper(chunks)
    assert out.shape == chunks.shape
    assert fw.fast_weights['token_count'] == 12
