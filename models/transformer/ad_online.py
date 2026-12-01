"""Bounded on-policy O/A/F history; the current action and feedback are placeholders."""
import numpy as np
import torch


class OnlineContext:
    def __init__(self,max_decisions=600,clear_each_episode=False,hide_reward=False):
        if max_decisions<1:raise ValueError('Positive context length required')
        self.capacity=max_decisions-1;self.clear_each_episode=clear_each_episode;self.hide_reward=hide_reward
        self.obs=np.zeros((self.capacity,9),np.float32);self.actions=np.zeros(self.capacity,np.int64);self.feedback=np.zeros((self.capacity,3),np.float32)
        self.size=0;self.decisions=0;self.pending=None
    def begin_episode(self):
        if self.pending is not None:raise ValueError('Uncommitted transition')
        if self.clear_each_episode:self.size=0
    def observe(self,obs,episode_start=False):
        if self.pending is not None:raise ValueError('Previous action has no feedback')
        self.pending=np.r_[obs['agent_pos']/np.array([16.,10.]),obs['lambda_values']/10.,float(episode_start),float(self.decisions==0),0.].astype(np.float32)
    def commit(self,action,reward,terminated,truncated):
        if self.pending is None or not 0<=action<4:raise ValueError('Missing observation or invalid action')
        if self.capacity:
            if self.size==self.capacity:
                self.obs[:-1]=self.obs[1:];self.actions[:-1]=self.actions[1:];self.feedback[:-1]=self.feedback[1:];self.size-=1
            self.obs[self.size]=self.pending;self.actions[self.size]=action;self.feedback[self.size]=[reward/10.,terminated,truncated];self.size+=1
        self.pending=None;self.decisions+=1


def pack_contexts(contexts,device='cpu'):
    if any(c.pending is None for c in contexts):raise ValueError('Current observations required')
    lengths=[c.size+1 for c in contexts];n=max(lengths);b=len(contexts)
    obs=np.zeros((b,n,9),np.float32);actions=np.zeros((b,n),np.int64);feedback=np.zeros((b,n,3),np.float32);valid=np.zeros((b,n),bool)
    for i,c in enumerate(contexts):
        k=c.size;obs[i,:k]=c.obs[:k];obs[i,k]=c.pending;obs[i,0,8]=1
        actions[i,:k]=c.actions[:k];feedback[i,:k]=c.feedback[:k];valid[i,:k+1]=True
        if c.hide_reward:feedback[i,:,0]=0
    return {k:torch.as_tensor(v,device=device) for k,v in dict(observations=obs,actions=actions,feedback=feedback,valid=valid).items()},torch.as_tensor(lengths,device=device)-1
