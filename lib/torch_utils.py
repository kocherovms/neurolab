from collections import defaultdict, namedtuple
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim

class LrSchedulerWrapper:
    def __init__(self, optimizer, hp_learn_rate_params, epochs_count):
        if hp_learn_rate_params.plateau is not None:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **hp_learn_rate_params.plateau._asdict())
            self.step = self.step_plateau
        elif hp_learn_rate_params.linear is not None:
            self.scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, **hp_learn_rate_params.linear._asdict(), total_iters=epochs_count)
            self.step = self.step_linear
        else:
            self.scheduler = None
            self.step = self.step_dummy

    def step_dummy(self, value):
        pass
    
    def step_plateau(self, value):
        self.scheduler.step(value)

    def step_linear(self, value=None):
        self.scheduler.step()

class ModelModeContextManager:
    def __init__(self, model, target_mode):
        self.training = model.training
        self.model = model

        match target_mode:
            case 'eval': self.model.eval()
            case 'train': self.model.train()
            case _: assert False, f'Unsupported {target_mode=}'

    def __enter__(self):
        pass

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.training:
            self.model.train()
        else:
            self.model.eval()
            
        return False

class TrainableModule(nn.Module):
    @property
    def is_trainable(self):
        return next(iter(self.parameters())).requires_grad

    @is_trainable.setter
    def is_trainable(self, value):
        self.requires_grad_(value)

def eval_guard(model):
    return ModelModeContextManager(model, 'eval')

eval_mode = eval_guard # alias with less surprising naming

def train_guard(model):
    return ModelModeContextManager(model, 'train')

train_mode = train_guard # alias with less surprising naming

def numpy_dtype_to_torch_dtype(np_dtype):
    return torch.from_numpy(np.array([], dtype=np_dtype)).dtype

def get_grad_norm_groups(model, group_names):
    norms = defaultdict(list)
    
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
            
        grad_sum_squares = torch.sum(param.grad.detach() ** 2).item()

        for group_name in group_names:
            if group_name in name:
                norms[group_name].append(grad_sum_squares)
                break

    result = {}
    
    for k, v in norms.items():
        result[k] = math.sqrt(sum(v)) if v else 0.0

    return result

def calc_group_grad_norms(model, name_prefix=''):
    result = {}
    
    for name, parameters in model.grad_norm_groups.items():
        grads = [p.grad.detach() for p in parameters if p.grad is not None]
        name = f'{name_prefix}{name}'
        
        if not grads:
            result[name] = 0.0
        else:
            # Compute L2 norm for the specific group
            x = torch.stack([torch.linalg.vector_norm(g) for g in grads])
            result[name] = torch.linalg.vector_norm(x).item()
            
    return result

calc_grad_norm_groups = calc_group_grad_norms # alias with a more suitable naming

def get_old_linear_anneal(start_value, end_value, steps_count):
    def anneal_param(step):
        if steps_count <= 0 or step >= steps_count:
            return end_value
            
        frac = 1 - step / steps_count
        return (start_value - end_value) * frac + end_value

    return anneal_param

def get_anneal(anneal_name, *args, **kwargs):
    match anneal_name:
        case 'const': return get_const_anneal(*args, **kwargs)
        case 'linear': return get_linear_anneal(*args, **kwargs)
        case 'trapezoid': return get_trapezoid_anneal(*args, **kwargs)
        case 'shark_fin': return get_shark_fin_anneal(*args, **kwargs)
        case _: assert False, f'Unsupported {anneal_name=}'

def get_const_anneal(a):
    def thunk(t):
        return a

    return thunk

def get_linear_anneal(a, b):
    def thunk(t):
        assert 0 <= t <= 1, t
        return a + t * (b - a)

    return thunk

def get_trapezoid_anneal(a, b, c, a_dur, b_dur):
    assert a_dur >= 0, a_dur
    assert b_dur >= 0, b_dur
    assert 0 <= (a_dur + b_dur) <= 1, (a_dur, b_dur)
    c_dur = 1 - a_dur - b_dur
    
    def thunk(t):
        if t < a_dur and a_dur > 0:
            return a + t * (b - a) / a_dur
        elif a_dur <= t < (a_dur + b_dur):
            return b
        else:
            if c_dur > 0:
                t = t - a_dur - b_dur
                return b + t * (c - b) / c_dur
            else:
                return c

    return thunk

def get_shark_fin_anneal(a, b, warm_dur=0.05):
    assert 0 <= warm_dur <= 1, warm_dur
    anneal_dur = 1 - warm_dur
    assert anneal_dur >= 0, anneal_dur
    
    def thunk(t):
        if t < warm_dur and warm_dur > 0:
            return 0 + t * (a - 0) / warm_dur
            
        progress = (t - warm_dur) / anneal_dur
        c = 0.5 * (1.0 + math.cos(math.pi * progress)) # smooth cosine from 1 to 0
        return a + (b - a) * (1 - c)

    return thunk


def init_linear_weights_cleanrl_style(l, gain=np.sqrt(2), bias_const=0.0):
    '''
    CleanRL style orthogonal initialization helper
    https://share.google/aimode/BDty0f9ZJZ6OXBFFQ
    '''
    nn.init.orthogonal_(l.weight, gain=gain)
    
    if l.bias is not None:
        nn.init.constant_(l.bias, bias_const)
        
    return l

def init_transformer_weights_cleanrl_style(t):
    '''
    Applies orthogonal initialization to the inner transformer blocks.
    https://share.google/aimode/BDty0f9ZJZ6OXBFFQ
    '''
    for name, param in t.named_parameters():
        if 'weight' in name and param.dim() >= 2:
            # Appling gain=1.0 keeps variance stable across depth
            nn.init.orthogonal_(param, gain=1.0)
        elif 'bias' in name:
            nn.init.constant_(param, 0.0)

    return t

WeightDecayParamGroups = namedtuple('WeightDecayParamGroups', 'decay, no_decay, decay_names, no_decay_names')

def get_weight_decay_param_groups(module, explicit_no_decay_params=set()):
    for p in explicit_no_decay_params:
        assert isinstance(p, torch.nn.parameter.Parameter)
    
    groups = WeightDecayParamGroups(
        decay=[],
        no_decay=[],
        decay_names=[],
        no_decay_names=[],
    )
    
    for name, param in module.named_parameters():
        if param in explicit_no_decay_params or param.ndim < 2:
            groups.no_decay.append(param)
            groups.no_decay_names.append(name)
        else:
            groups.decay.append(param)
            groups.decay_names.append(name)

    return groups
