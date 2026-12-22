"""Integrated research prototype: perception, dynamics, planning, replay."""
import torch
from ywm_env import Environment,Perception,parse_goal
from ywm_memory import Replay

class System:
    def __init__(self,model,env=None,seed=7):
        self.model=model;self.env=env or Environment()
        self.perception=Perception();self.replay=Replay(seed=seed)
        self.rng=torch.Generator().manual_seed(seed)
    @torch.no_grad()
    def action(self,x,goal,horizon=5,candidates=128):
        a=torch.zeros(candidates,horizon,len(x),2)
        a[:,:,0]=torch.randn(candidates,horizon,2,generator=self.rng)*.08
        a[0]=0
        a[1,:,0]=(goal-x[0,:2]-x[0,2:]*horizon).clamp(-.1,.1)/horizon
        a=a.clamp(-.1,.1)
        y,_=self.model.rollout(x[None].expand(candidates,-1,-1),a)
        cost=(y[:,-1,0,:2]-goal).square().sum(-1)+.01*a.square().sum((1,2,3))
        return a[cost.argmin(),0]
    def run(self,command,steps=20,control=True):
        goal=parse_goal(command)
        self.env.reset();self.perception.reset()
        x=self.perception.observe(self.env.render(),self.env.state[:,2:])
        states=[x];actions=[]
        initial=float((self.env.state[0,:2]-goal).norm())
        for _ in range(steps):
            a=self.action(x,goal) if control else torch.zeros(len(x),2)
            self.env.step(a)
            x=self.perception.observe(self.env.render())
            states.append(x);actions.append(a)
        self.replay.add(torch.stack(states)[None],torch.stack(actions)[None])
        return dict(initial_distance=initial,final_distance=float((self.env.state[0,:2]-goal).norm()))
