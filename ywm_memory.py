"""Bounded replay and transactional adaptation with held-out validation."""
import copy
import random
import torch
from ywm import evaluate

class Replay:
    def __init__(self,capacity=256,seed=7):
        if capacity<1: raise ValueError("capacity")
        self.capacity=capacity
        self.rng=random.Random(seed)
        self.items=[]
        self.episodes={}
        self.seen=0
    def add(self,x,a):
        for s,u in zip(x,a):
            item=(s.detach().cpu().clone(),u.detach().cpu().clone())
            self.seen+=1
            if len(self.items)<self.capacity: self.items.append(item)
            else:
                i=self.rng.randrange(self.seen)
                if i<self.capacity: self.items[i]=item
    def sample(self,count):
        if count<1 or not self.items: raise ValueError("empty replay or invalid count")
        rows=self.rng.sample(self.items,min(count,len(self.items)))
        return torch.stack([r[0] for r in rows]),torch.stack([r[1] for r in rows])

def adapt(model,train,validation,retention,replay=None,steps=20,lr=.001,tolerance=.05):
    """Return candidate metrics; promote only on improvement and retention."""
    if steps<1 or lr<=0 or tolerance<0: raise ValueError("invalid adaptation settings")
    candidate=copy.deepcopy(model)
    for p in candidate.parameters(): p.requires_grad_(False)
    candidate.adapter.weight.requires_grad_(True)
    opt=torch.optim.Adam(candidate.adapter.parameters(),lr=lr)
    before=evaluate(model,*validation)['mse']
    old=evaluate(model,*retention)['mse']
    x,a=train
    for _ in range(steps):
        y,_=candidate.rollout(x[:,0],a)
        loss=(y-x[:,1:]).square().mean()
        if replay is not None and replay.items:
            rx,ra=replay.sample(16)
            ry,_=candidate.rollout(rx[:,0],ra)
            loss=loss+.5*(ry-rx[:,1:]).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    new=evaluate(candidate,*validation)['mse']
    kept=evaluate(candidate,*retention)['mse']
    accepted=new<before and kept<=old*(1+tolerance) and all(torch.isfinite(p).all() for p in candidate.parameters())
    if accepted: model.load_state_dict(candidate.state_dict())
    return dict(before=before,candidate=new,retention_before=old,retention_candidate=kept,accepted=accepted)
