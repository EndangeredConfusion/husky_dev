"""Small causal O/A/F Transformer with right padding and explicit boundary features."""
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    width:int=128
    heads:int=4
    layers:int=4
    max_decisions:int=1200
    dropout:float=0.0
    input_mode:str='state_lambda'
    qk_norm:bool=False


def collate_windows(windows,device='cpu',input_mode='state_lambda'):
    if not windows:raise ValueError('Empty batch')
    lengths=[len(w['actions']) for w in windows];n=max(lengths);b=len(windows)
    if min(lengths)<1:raise ValueError('Empty window')
    obs=np.zeros((b,n,9),np.float32);actions=np.zeros((b,n),np.int64);feedback=np.zeros((b,n,3),np.float32);valid=np.zeros((b,n),bool)
    at_goal=np.zeros((b,n),bool)
    for i,w in enumerate(windows):
        k=lengths[i];position=w['observations']['position']
        obs[i,:k,:2]=position/[16.,10.];obs[i,:k,2:6]=w['observations']['lambda_values']/10.
        obs[i,:k,6:]=np.stack([w['boundaries'][key] for key in ['episode_start','history_start','window_start']],axis=-1)
        actions[i,:k]=w['actions'];valid[i,:k]=True
        feedback[i,:k]=np.stack([w['feedback']['reward']/10.,w['feedback']['terminated'],w['feedback']['truncated']],axis=-1)
        at_goal[i,:k]=np.any(np.all(position[:,None,:]==np.array([[1,1],[15,1],[1,9],[15,9]])[None,:,:],axis=-1),axis=-1)
    batch={k:torch.as_tensor(v,device=device) for k,v in dict(observations=obs,actions=actions,feedback=feedback,valid=valid,at_goal=at_goal).items()}
    batch['targets']=batch['actions'].clone()
    if input_mode=='lambda_prefix':batch=prefix_batch(batch)
    elif input_mode!='state_lambda':raise ValueError('Unknown input mode')
    return batch


def prefix_batch(batch):
    """Fixed-task conversion, also supporting legacy evaluation callers."""
    obs=batch['observations']
    if obs.shape[-1]==5:
        if 'task_lambda' not in batch:raise ValueError('Missing task prefix')
        return batch
    if obs.shape[-1]!=9:raise ValueError('Invalid observation width')
    lam=obs[:,0,2:6]
    if not torch.all((obs[:,:,2:6]==lam[:,None,:]) | ~batch['valid'][:,:,None]):
        raise ValueError('Lambda prefix requires constant lambda within each window')
    return {**batch,'observations':torch.cat([obs[:,:,:2],obs[:,:,6:]],dim=-1),'task_lambda':lam}


def loss_mask(valid,mode):
    if mode not in ('all','tail'):raise ValueError('Unknown loss mode')
    if valid.ndim!=2 or not valid.any(dim=1).all() or (valid[:,1:] & ~valid[:,:-1]).any():raise ValueError('Only nonempty right-padded sequences supported')
    if mode=='all':return valid
    return valid & (torch.arange(valid.shape[1],device=valid.device)[None,:]>=valid.sum(dim=1)[:,None]//2)


class Block(nn.Module):
    def __init__(self,c):
        super().__init__();self.heads=c.heads;self.dropout=c.dropout
        self.qk_norm=c.qk_norm
        self.norm1=nn.LayerNorm(c.width);self.qkv=nn.Linear(c.width,3*c.width);self.proj=nn.Linear(c.width,c.width)
        self.norm2=nn.LayerNorm(c.width);self.ff=nn.Sequential(nn.Linear(c.width,4*c.width),nn.GELU(),nn.Linear(4*c.width,c.width))
        if self.qk_norm:
            # Positive learnable cosine-logit scale, one per head; no RNG draw.
            self.qk_log_scale=nn.Parameter(torch.full((c.heads,1,1),math.log(math.sqrt(c.width//c.heads))))
    def forward(self,x):
        b,n,d=x.shape;q,k,v=self.qkv(self.norm1(x)).reshape(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        if self.qk_norm:
            q=(F.normalize(q.float(),dim=-1,eps=1e-6)*self.qk_log_scale.exp()).to(v.dtype)
            k=F.normalize(k.float(),dim=-1,eps=1e-6).to(v.dtype)
            y=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=self.dropout if self.training else 0.,scale=1.)
        else:
            y=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=self.dropout if self.training else 0.)
        x=x+self.proj(y.transpose(1,2).reshape(b,n,d));return x+self.ff(self.norm2(x))


class ADTransformer(nn.Module):
    def __init__(self,config=None):
        super().__init__();self.config=config or ModelConfig();c=self.config
        if c.width%c.heads:raise ValueError('Width must divide heads')
        if c.input_mode not in ('state_lambda','lambda_prefix'):raise ValueError('Unknown input mode')
        self.has_prefix=c.input_mode=='lambda_prefix'
        self.obs=nn.Linear(5 if self.has_prefix else 9,c.width);self.action=nn.Embedding(4,c.width);self.feedback=nn.Linear(3,c.width)
        if self.has_prefix:self.task=nn.Linear(4,c.width)
        self.types=nn.Embedding(4 if self.has_prefix else 3,c.width);self.position=nn.Embedding(c.max_decisions*3+int(self.has_prefix),c.width)
        self.blocks=nn.ModuleList([Block(c) for _ in range(c.layers)]);self.norm=nn.LayerNorm(c.width);self.head=nn.Linear(c.width,4)
    def forward(self,batch):
        if self.has_prefix:batch=prefix_batch(batch)
        valid=batch['valid'];loss_mask(valid,'all');b,n=valid.shape
        if n>self.config.max_decisions:raise ValueError('Context too long')
        # Right padding is after every valid query; causality excludes it from valid keys.
        obs=batch['observations'].masked_fill(~valid[:,:,None],0)
        actions=batch['actions'].masked_fill(~valid,0);feedback=batch['feedback'].masked_fill(~valid[:,:,None],0)
        tokens=torch.stack([self.obs(obs),self.action(actions),self.feedback(feedback)],dim=2)
        tokens=tokens+self.types.weight[None,None,:3,:]
        x=tokens.reshape(b,3*n,-1)
        if self.has_prefix:
            prefix=self.task(batch['task_lambda'])+self.types.weight[3]
            x=torch.cat([prefix[:,None,:],x],dim=1)
        x=x+self.position(torch.arange(x.shape[1],device=valid.device))[None,:,:]
        for block in self.blocks:x=block(x)
        return self.head(self.norm(x[:,int(self.has_prefix)::3,:]))


def action_loss(logits,targets,valid,mode='all'):
    mask=loss_mask(valid,mode)
    return F.cross_entropy(logits[mask].float(),targets[mask])
