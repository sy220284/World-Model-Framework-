"""Yi World Model: object-centric, gated relational dynamics prototype."""
import argparse, json, time, torch
from torch import nn

def sample(batch,n,steps,seed):
 g=torch.Generator().manual_seed(seed)
 p=torch.rand(batch,n,2,generator=g)*2-1; v=torch.randn(batch,n,2,generator=g)*.08
 states=[]; actions=[]
 for t in range(steps+1):
  states.append(torch.cat([p,v],-1))
  if t==steps: break
  a=torch.zeros_like(p); a[:,0]=torch.randn(batch,2,generator=g)*.05; actions.append(a)
  r=p[:,None,:,:]-p[:,:,None,:]; d=r.square().sum(-1,keepdim=True)
  force=(r*torch.exp(-d*8)*.025).sum(2)
  v=v*.98+force+a; p=p+v
 return torch.stack(states,1),torch.stack(actions,1)

class World(nn.Module):
 def __init__(self,h=48,sparse=True):
  super().__init__(); self.sparse=sparse
  self.edge=nn.Sequential(nn.Linear(5,h),nn.SiLU(),nn.Linear(h,2))
  self.local=nn.Sequential(nn.Linear(8,h),nn.SiLU(),nn.Linear(h,2))
  self.adapter=nn.Linear(4,2,bias=False); nn.init.zeros_(self.adapter.weight)
 def forward(self,x,a):
  b,n,_=x.shape; p,v=x.split(2,-1); r=p[:,None]-p[:,:,None]; dv=v[:,None]-v[:,:,None]; d=r.square().sum(-1)
  mask=~torch.eye(n,dtype=torch.bool,device=x.device)[None].expand(b,-1,-1)
  if self.sparse: mask=mask & (d<.65)
  i,j,k=mask.nonzero(as_tuple=True); e=torch.cat([r[i,j,k],dv[i,j,k],d[i,j,k,None]],-1)
  msg=self.edge(e); agg=torch.zeros(b*n,2,device=x.device).index_add(0,i*n+j,msg).reshape(b,n,2)
  nv=v+self.local(torch.cat([x,a,agg],-1))+self.adapter(x); return torch.cat([p+nv,nv],-1),len(i)
 def rollout(self,x,actions):
  out=[]; edges=0
  for a in actions.unbind(1):
   x,c=self(x,a); out.append(x); edges+=c
  return torch.stack(out,1),edges

def train(model,x,a,epochs):
 opt=torch.optim.Adam(model.parameters(),lr=.002)
 for _ in range(epochs):
  for i in torch.randperm(len(x)).split(32):
   pred,_=model.rollout(x[i,0],a[i]); loss=(pred-x[i,1:]).square().mean(); opt.zero_grad(); loss.backward(); opt.step()

def evaluate(model,x,a):
 with torch.no_grad():
  y,e=model.rollout(x[:,0],a); return {'mse':float((y-x[:,1:]).square().mean()),'edge_evaluations':e,'final_mse':float((y[:,-1]-x[:,-1]).square().mean())}

def plan(model,x,goal,horizon=5,candidates=64):
 # random shooting, action-conditioned counterfactual predictions
 a=torch.zeros(candidates,horizon,x.shape[0],2); a[:,:,0]=torch.randn(candidates,horizon,2)*.05
 with torch.no_grad():
  y,_=model.rollout(x.unsqueeze(0).expand(candidates,-1,-1),a); cost=(y[:,-1,0,:2]-goal).square().sum(-1)+.01*a.square().sum((1,2,3)); return a[cost.argmin(),0]

def main():
 parser=argparse.ArgumentParser(); parser.add_argument('--epochs',type=int,default=20); args=parser.parse_args(); torch.set_num_threads(1)
 x,a=sample(256,8,5,1); test,ta=sample(96,8,8,2); ood,oa=sample(96,12,8,3); results={}
 for sparse in (False,True):
  torch.manual_seed(7); m=World(sparse=sparse); start=time.perf_counter(); train(m,x,a,args.epochs); name='sparse' if sparse else 'dense'; results[name]={'test':evaluate(m,test,ta),'ood':evaluate(m,ood,oa),'train_seconds':time.perf_counter()-start}; torch.save(m.state_dict(),name+'.pt')
  if sparse:
   action=plan(m,test[0,0],torch.tensor([.5,.5])); assert action.shape==(8,2)
   # local adaptation: freeze shared dynamics, update only adapter on shifted observations
   for p in m.parameters(): p.requires_grad_(False)
   m.adapter.weight.requires_grad_(True); opt=torch.optim.Adam(m.adapter.parameters(),lr=.001)
   shifted,sa=sample(96,8,5,4); shifted=shifted.clone(); shifted[:,:, :,2:]*=1.1
   # use coherent shifted initial velocities with subsequent observed positions; synthetic adaptation smoke test only
   before=evaluate(m,shifted[64:],sa[64:]); old=m.adapter.weight.detach().clone()
   for _ in range(10):
    y,_=m.rollout(shifted[:64,0],sa[:64]); loss=(y-shifted[:64,1:]).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
   after=evaluate(m,shifted[64:],sa[64:]); retention=evaluate(m,test,ta)
   accepted=after['mse']<before['mse'] and retention['mse']<=results[name]['test']['mse']*1.05
   if not accepted:
    with torch.no_grad(): m.adapter.weight.copy_(old)
   results['adaptation']={'before':before,'candidate':after,'accepted':accepted,'retention':retention}
 print(json.dumps(results,indent=2)); open('results.json','w').write(json.dumps(results,indent=2))
if __name__=='__main__': main()
