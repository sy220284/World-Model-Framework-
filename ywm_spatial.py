"""V0.2 spatial-index prototype; preserves the V0.1 baseline."""
import math
from collections import defaultdict
import torch
from ywm import World

def spatial_edges(p, radius):
    """CPU cell list, exact radius filter, deterministic directed edge order."""
    if p.device.type != "cpu":
        raise ValueError("V0.2 cell index currently supports CPU only")
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    cells = torch.floor(p.detach() / radius).to(torch.int64).tolist()
    candidates = []
    for b, points in enumerate(cells):
        grid = defaultdict(list)
        for j, (u, v) in enumerate(points):
            grid[u, v].append(j)
        for j, (u, v) in enumerate(points):
            for k in sorted(k for du in (-1,0,1) for dv in (-1,0,1)
                            for k in grid.get((u+du,v+dv), ()) if k != j):
                candidates.append((b,j,k))
    idx = torch.tensor(candidates, dtype=torch.long, device=p.device).reshape(-1,3)
    i,j,k = idx.unbind(1)
    d = (p[i,k]-p[i,j]).square().sum(-1)
    return idx[d < radius**2], len(candidates)

class SpatialWorld(World):
    def __init__(self, h=48, radius=math.sqrt(.65), max_neighbors=None):
        super().__init__(h=h, sparse=True)
        if max_neighbors is not None and max_neighbors < 1:
            raise ValueError("max_neighbors must be positive")
        self.radius = radius
        self.max_neighbors = max_neighbors
        self.last_candidates = 0
    def forward(self,x,a):
        b,n,_=x.shape
        p,v=x.split(2,-1)
        idx,self.last_candidates=spatial_edges(p,self.radius)
        if self.max_neighbors is not None and len(idx):
            i,j,k=idx.unbind(1)
            d=(p[i,k]-p[i,j]).square().sum(-1)
            # Stable nearest-neighbor selection per receiver.
            order=torch.argsort(d,stable=True).tolist()
            counts=defaultdict(int); keep=[]
            for q in order:
                key=(int(i[q]),int(j[q]))
                if counts[key]<self.max_neighbors:
                    keep.append(q); counts[key]+=1
            idx=idx[sorted(keep)]
        i,j,k=idx.unbind(1)
        r=p[i,k]-p[i,j]; dv=v[i,k]-v[i,j]
        e=torch.cat([r,dv,r.square().sum(-1,keepdim=True)],-1)
        agg=x.new_zeros(b*n,2).index_add(0,i*n+j,self.edge(e)).reshape(b,n,2)
        nv=v+self.local(torch.cat([x,a,agg],-1))+self.adapter(x)
        return torch.cat([p+nv,nv],-1),len(idx)
