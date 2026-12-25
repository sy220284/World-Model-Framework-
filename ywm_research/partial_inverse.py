"""One-window experimental inverse decomposition of paid training columns.

No modification to the ordinary bounded scheduler. A local goal is only a
proposal constraint, never an observed intermediate label or reusable proof.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter, process_time

from .birth import EvidenceLedger, _data, _mse, _number
from .bounded_structure import StructureResult, _Search, _binary_valid, _key
from .structure import Capability, Expr


def _outer_target(mode, peer, targets):
    """Return informative indices/values for child under one known operand.

    min/max and zero multiplication/division may leave inequality or undefined
    cases. We omit only genuinely uninformative rows, never guess their labels;
    the complete forward expression will be scored on every training row.
    """
    indices,values=[],[]
    for i,(p,y) in enumerate(zip(peer,targets,strict=True)):
        try:
            if mode=="min":
                if y>p: return None
                if y==p: continue
                x=y
            elif mode=="max":
                if y<p: return None
                if y==p: continue
                x=y
            elif mode=="add": x=y-p
            elif mode=="sub": x=y+p
            elif mode=="reverse_sub": x=p-y
            elif mode=="mul":
                if p==0:
                    if y!=0: return None
                    continue
                x=y/p
            elif mode=="div":
                if p==0: return None
                x=y*p
            elif mode=="reverse_div":
                if y==0:
                    if p!=0: return None
                    continue
                if p==0: return None
                x=p/y
                if x==0: return None
            else:
                raise ValueError("unknown inverse operation")
        except ArithmeticError:
            return None
        if not math.isfinite(x): return None
        indices.append(i);values.append(x)
    return (tuple(indices),tuple(values)) if indices else None


def _wrap(mode, peer, child):
    if mode.startswith("reverse_"):
        return Expr.call(mode[8:],peer,child)
    return Expr.call(mode,child,peer)


_PAIR_MODES=("add","sub","reverse_sub","mul","div","reverse_div")


@dataclass(frozen=True,slots=True)
class DecompositionResult(StructureResult):
    auxiliary_rows: int
    auxiliary_row_limit: int
    inverse_goal_rows: int
    projection_rows: int
    match_rows: int
    decomposition_goals: int
    decomposition_trials: int
    decomposition_matches: int

    def to_record(self):
        result=StructureResult.to_record(self)
        result["scope"]="one local inverse level; projected signatures are proposal-only, not observed substate labels or semantic equivalence"
        result["combined_node_rows"]=self.node_row_cost+self.auxiliary_rows
        return result


class _Decomposed(_Search):
    def __init__(self,*args):
        super().__init__(*args)
        self.original_nodes=self.node_budget
        self.aux_limit=4*self.budget*len(self.rows)
        self.inverse_goal_rows=self.projection_rows=self.match_rows=0
        self.decomposition_goals=self.decomposition_trials=self.decomposition_matches=0
        self.attempted=False
        self.decomposition_limit=0

    @property
    def aux(self):
        return self.inverse_goal_rows+self.projection_rows+self.match_rows

    def charge(self,kind,rows):
        used=self.aux+rows
        n=len(self.rows)
        if used>self.aux_limit or self.nodes*n+used>self.original_nodes*n:
            return False
        setattr(self,kind,getattr(self,kind)+rows)
        # Reserve whole expanded-node units conservatively. Every ordinary
        # score (including later baseline stages) sees the reduced ceiling.
        self.node_budget=self.original_nodes-math.ceil(used/n)
        return True

    def available(self):
        return self.ready() and self.trials<self.decomposition_limit

    def propose(self,wrap,child):
        if not self.available(): return
        self.decomposition_matches+=1
        before=self.trials
        self.score(wrap(child),infer=False)
        self.decomposition_trials+=self.trials-before

    def solve_goal(self,pool,indices,values,wrap):
        if not self.available() or len(indices)<4: return
        self.decomposition_goals+=1
        # Four to six informative rows only hash a proposal. All training
        # rows, including masked or unsampled ones, determine forward score.
        positions=tuple(i*(len(indices)-1)//(min(6,len(indices))-1)
                        for i in range(min(6,len(indices))))
        rs=tuple(indices[i] for i in positions)
        k=len(rs)
        # The coordinate projection plus both passes of _key are counted,
        # including goal hashing and signatures that find no matching column.
        if not self.charge("projection_rows",3*k): return
        goal=tuple(values[i] for i in positions)
        projected=[];table={}
        for candidate in pool:
            if not self.charge("projection_rows",3*k): return
            column=tuple(candidate.predictions[i] for i in rs)
            projected.append((candidate.expr,column))
            bucket=table.setdefault(_key(column),[])
            if len(bucket)<2: bucket.append(candidate.expr)
        for match in table.get(_key(goal),()):
            self.propose(wrap,match)
        # Binary child from two already paid columns. Single-valued inversion
        # on the small projection proposes a full forward AST under budget.
        for mode in _PAIR_MODES:
            for peer,column in projected:
                if not self.available() or not self.charge("match_rows",3*k): return
                required=_outer_target(mode,column,goal)
                if required is None or len(required[0])!=k: continue
                for other in table.get(_key(required[1]),()):
                    child=_wrap(mode,peer,other)
                    if _binary_valid(child.name,*child.args):
                        self.propose(wrap,child)
        # Piecewise child compositions can be proposed by complementary
        # partial equality coverage. No row-wise branch tree is enumerated.
        full=(1<<k)-1
        for mode in ("min","max"):
            seen={}
            for expr,column in projected:
                if not self.available() or not self.charge("match_rows",k): return
                mask=0
                for i,(x,y) in enumerate(zip(column,goal,strict=True)):
                    if (mode=="min" and x<y-1e-10) or (mode=="max" and x>y+1e-10):
                        break
                    if abs(x-y)<=1e-10: mask|=1<<i
                else:
                    if not mask: continue
                    for old,peer in seen.items():
                        if not self.charge("match_rows",1): return
                        if old|mask==full:
                            self.propose(wrap,Expr.call(mode,expr,peer))
                            break
                    seen.setdefault(mask,expr)

    def decompose(self):
        self.decomposition_limit=min(self.budget,self.trials+max(1,self.budget//8))
        pool=sorted(self.behaviors.values(),key=lambda c:(c.size,c.expr.digest()))[:128]
        n=len(self.rows)
        # Try only genuine clipping masks before unconstrained inverses.
        for peer in pool:
            for mode in ("min","max"):
                if not self.available() or not self.charge("inverse_goal_rows",n): return
                goal=_outer_target(mode,peer.predictions,self.targets)
                if goal and 4<=len(goal[0])<n:
                    self.solve_goal(pool,*goal,lambda child,m=mode,p=peer.expr:_wrap(m,p,child))
        # tanh is single-valued on the finite interior. No sin/cos/abs
        # inverse branch explosion or assumed principal-branch answer.
        for mode in ("tanh","neg"):
            if not self.available() or not self.charge("inverse_goal_rows",2*n if mode=="tanh" else n): return
            if mode=="tanh" and not all(-1<y<1 for y in self.targets): continue
            goal=tuple(math.atanh(y) if mode=="tanh" else -y for y in self.targets)
            self.solve_goal(pool,tuple(range(n)),goal,lambda child,m=mode:Expr.call(m,child))
        # Keep arithmetic subgoals limited and diverse. One level only.
        for mode in _PAIR_MODES:
            for peer in pool[:16]:
                if not self.available() or not self.charge("inverse_goal_rows",n): return
                if peer.expr.kind=="const" and peer.expr.value in (0,1): continue
                goal=_outer_target(mode,peer.predictions,self.targets)
                if goal:
                    self.solve_goal(pool,*goal,lambda child,m=mode,p=peer.expr:_wrap(m,p,child))

    def regress(self,limit):
        super().regress(limit)
        # One explicit window between ordinary unary coverage and deep beam.
        # This uses the existing scheduler without modifying it or its data.
        if not self.attempted and self.stage_start[0]=="second_readout":
            self.attempted=True
            if self.ready(): self.decompose()


def fit_decomposed(rows,targets,*,budget,validation_rows=None,validation_targets=None,
                   tolerance=1e-8,max_nodes=64,expanded_node_budget=None,
                   evidence=None,train_ids=None,validation_ids=None):
    """Explicit research backend; same bounded limits, shared auxiliary ceiling.

    This separate entry point deliberately does not modify the frozen
    fit_structure/open evaluation path. Independent validation vetoes only.
    """
    started,wall=process_time(),perf_counter()
    if type(budget) is not int or not 1<=budget<=4096:
        raise ValueError("bounded candidate budget must be in [1,4096]")
    if type(max_nodes) is not int or not 1<=max_nodes<=128:
        raise ValueError("invalid expanded expression limit")
    if expanded_node_budget is None: expanded_node_budget=budget*max_nodes
    if type(expanded_node_budget) is not int or not 1<=expanded_node_budget<=budget*max_nodes:
        raise ValueError("invalid aggregate expanded node budget")
    tolerance=_number(tolerance)
    if tolerance<0: raise ValueError("negative tolerance")
    rows,targets,names=_data(rows,targets)
    if budget*len(rows)>2_000_000: raise ValueError("training column storage bound exceeded")
    if (validation_rows is None)!=(validation_targets is None):
        raise ValueError("supply both validation rows and targets")
    vr,vy=(),()
    if validation_rows is not None:
        vr,vy,vnames=_data(validation_rows,validation_targets)
        if len(vr)<2 or names!=vnames:
            raise ValueError("independent validation needs matching schema and two rows")
    if evidence is not None:
        if not isinstance(evidence,EvidenceLedger) or train_ids is None or (vr and validation_ids is None):
            raise ValueError("explicit sample identities required for evidence ledger")
        evidence.reserve(train_ids,rows,targets,validation_ids or (),vr,vy)
    elif train_ids is not None or validation_ids is not None:
        raise ValueError("sample identities require an evidence ledger")
    else:
        val=[tuple(row.items()) for row in vr]
        if len(val)!=len(set(val)) or set(val)&{tuple(row.items()) for row in rows}:
            raise ValueError("duplicate or exposed validation inputs")
    search=_Decomposed(rows,targets,names,budget,max_nodes,expanded_node_budget,tolerance)
    search.run()
    best=search.best
    cap=Capability(names,best.expr) if best else None
    loss=best.loss if best else None
    reason=("fitted" if best and loss<=tolerance else
            "candidate_budget" if search.trials>=budget else
            "node_budget" if search.nodes>=search.node_budget else
            "generation_budget" if search.generated>=search.max_generated else "exhausted")
    validation_loss=None
    evaluated=validation_nodes=0
    status="proposed" if cap else "abstain"
    vs,vwall=process_time(),perf_counter()
    if cap and vr:
        pred=[]
        try:
            for row in vr:
                evaluated+=1;validation_nodes+=best.size
                pred.append(_number(cap.expr.evaluate(row)))
            error=_mse(pred,vy)
            validation_loss=error if math.isfinite(error) else None
        except (ArithmeticError,ValueError):
            pass
        status=("admitted" if validation_loss is not None and loss<=tolerance
                and validation_loss<=tolerance else "rejected")
    vc,vw=process_time()-vs,perf_counter()-vwall
    return DecompositionResult(cap,loss,validation_loss,status,search.trials,search.generated,
        search.invalid,search.struct_dups,search.behavior_dups,search.nodes,expanded_node_budget,
        search.trials*len(rows),search.nodes*len(rows),search.cache.node_rows,search.cache.hits,
        search.coefficients,search.residual_probes,search.coverage_probes,search.inverse_probes,
        search.inverse_proposals,dict(search.ops),evaluated,validation_nodes,
        process_time()-started,perf_counter()-wall,vc if vr else 0.,vw if vr else 0.,
        reason,tuple(search.stages),search.aux,search.aux_limit,search.inverse_goal_rows,
        search.projection_rows,search.match_rows,search.decomposition_goals,
        search.decomposition_trials,search.decomposition_matches)
