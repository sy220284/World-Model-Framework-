"""Sparse candidate law identification from observed transitions.
Identifies coefficients within a supplied library, not arbitrary causal graphs.
"""
import torch
from torch import nn

class LawModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("coefficients",torch.zeros(4,dtype=torch.float64))
    @staticmethod
    def features(x,a):
        p,v=x.double().split(2,-1)
        r=p[:,None]-p[:,:,None]
        d=r.square().sum(-1,keepdim=True)
        return torch.stack([v,a.double(),(r*torch.exp(-8*d)).sum(2),-p],-1)
    def fit(self,x,a,next_x,threshold=1e-6):
        f=self.features(x,a).reshape(-1,4)
        y=next_x[...,2:].double().reshape(-1,1)
        if torch.linalg.matrix_rank(f)<4:
            raise ValueError("insufficient excitation for identification")
        c=torch.linalg.lstsq(f,y).solution[:,0]
        active=c.abs()>threshold
        c[~active]=0
        if active.any():
            c[active]=torch.linalg.lstsq(f[:,active],y).solution[:,0]
        self.coefficients.copy_(c)
        return self
    def forward(self,x,a):
        v=(self.features(x,a)@self.coefficients).to(x.dtype)
        return torch.cat([x[...,:2]+v,v],-1),0
    def rollout(self,x,actions):
        out=[]
        for a in actions.unbind(1):
            x,_=self(x,a);out.append(x)
        return torch.stack(out,1),0
