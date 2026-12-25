"""Experimental residual-driven capability growth, not general emergence."""
import numpy as np
from dataclasses import dataclass

@dataclass
class Budget:
    remaining: int
    spent: int = 0
    def charge(self, n):
        if n > self.remaining:
            return False
        self.remaining -= n
        self.spent += n
        return True

class Emergence:
    def __init__(self, dimension, budget, seed=0, recursive=True):
        self.dimension = dimension
        self.budget = Budget(budget)
        self.rng = np.random.default_rng(seed)
        self.nodes = []
        self.recursive = recursive
        self.width = 4
        self.history = []

    def features(self, x, nodes=None):
        nodes = self.nodes if nodes is None else nodes
        f = np.asarray(x, dtype=float)
        for parents, w in nodes:
            z = np.tanh(f[:, parents] @ w)
            f = np.column_stack((f, z))
        return f

    def fit(self, x, y, validation, rounds=20):
        x, y = np.asarray(x), np.asarray(y)
        vx, vy = map(np.asarray, validation)
        if x.ndim != 2 or x.shape[1] != self.dimension:
            raise ValueError("invalid observation shape")
        if not len(x) or not len(vx):
            raise ValueError("empty data")
        def solve(f):
            return np.linalg.solve(f.T @ f + 1e-4*np.eye(f.shape[1]), f.T @ y)
        def loss(f, w):
            return float(np.mean((f @ w-vy)**2))
        f, vf = self.features(x), self.features(vx)
        if not self.budget.charge((len(x)+len(vx))*f.shape[1]**2+f.shape[1]**3):
            raise ValueError("insufficient initial budget")
        self.readout = solve(f)
        score = loss(vf,self.readout)
        for _ in range(rounds):
            k = f.shape[1]
            width = min(self.width, k if self.recursive else self.dimension)
            # Account for candidate fitting and validation using a common proxy.
            if not self.budget.charge((len(x)+len(vx))*((k+1)**2+width)+ (k+1)**3):
                break
            residual = y-f @ self.readout
            residual = residual.reshape(len(x),-1)
            limit = k if self.recursive else self.dimension
            relevance = np.linalg.norm(f[:,:limit].T @ residual,axis=1)
            p = (relevance+1e-8)/(relevance+1e-8).sum()
            parents = self.rng.choice(limit,width,replace=False,p=p)
            # Learn a projection from observed residuals, rather than enumerate named functions.
            w = f[:,parents].T @ residual
            u, _, _ = np.linalg.svd(w,full_matrices=False)
            direction = u[:,0] * self.rng.uniform(.5,2)
            cf = np.column_stack((f,np.tanh(f[:,parents] @ direction)))
            cv = np.column_stack((vf,np.tanh(vf[:,parents] @ direction)))
            cw = solve(cf)
            candidate = loss(cv,cw)
            accepted = bool(np.isfinite(candidate) and candidate < score-1e-6)
            self.history.append(dict(accepted=accepted,loss=candidate,cost=self.budget.spent))
            if accepted:
                self.nodes.append((parents,direction))
                f,vf,self.readout,score = cf,cv,cw,candidate
                self.width = min(self.width+1,8)
            else:
                self.width = max(1,self.width-1)
        return self

    def predict(self,x):
        return self.features(x) @ self.readout

def experiment(seed=0,budget=2000000):
    rng=np.random.default_rng(seed)
    x=rng.uniform(-2,2,(900,3))
    # Synthetic action-conditioned transitions; no target function is passed to the learner.
    y=(x[:,0]+np.tanh(x[:,1]*2+x[:,2])+np.tanh(x[:,0]+np.tanh(x[:,1]*2+x[:,2])))[:,None]
    out={}
    for recursive in (False,True):
        model=Emergence(3,budget,seed,recursive).fit(x[:400],y[:400],(x[400:650],y[400:650]),rounds=100)
        out[str(recursive)]=dict(test_mse=float(np.mean((model.predict(x[650:])-y[650:])**2)),cost_proxy=model.budget.spent,nodes=len(model.nodes))
    return out

if __name__ == "__main__":
    import json
    print(json.dumps([experiment(seed) for seed in range(5)],indent=2))
