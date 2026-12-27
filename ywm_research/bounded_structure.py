"""Experimental bounded, bottom-up scalar structure search.

Independent research backend, not the default symbolic scheduler. It uses the
same finite primitive grammar, scored-candidate and expanded-expression limits.
Training-output fingerprints and inverse constraints only *propose* expressions;
every proposed executable candidate must pass the ordinary training score.
Validation cannot select, refine, or retry candidates.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement, product
import math
from time import perf_counter, process_time

from .birth import (
    EvidenceLedger, _Candidate, _TrainingColumns, _affine, _correlation,
    _data, _mean, _mse, _number,
)
from .structure import Capability, COMMUTATIVE, Expr, OP_ARITY

_UNARY = tuple(op for op in OP_ARITY if OP_ARITY[op] == 1)
_BINARY = tuple(op for op in OP_ARITY if OP_ARITY[op] == 2)


@dataclass(frozen=True, slots=True)
class StructureResult:
    capability: Capability | None
    train_loss: float | None
    validation_loss: float | None
    status: str
    trials: int
    generated_candidates: int
    invalid_trials: int
    structural_duplicates: int
    behavior_duplicates: int
    expanded_nodes: int
    expanded_node_budget: int
    row_evaluations: int
    node_row_cost: int
    execution_node_rows: int
    cache_hits: int
    coefficient_fits: int
    residual_probes: int
    coverage_probes: int
    inverse_probes: int
    inverse_proposals: int
    operator_trials: dict
    validation_evaluations: int
    validation_node_rows: int
    cpu_seconds: float
    wall_seconds: float
    validation_cpu_seconds: float
    validation_wall_seconds: float
    stop_reason: str
    stages: tuple[dict,...]

    @property
    def spent(self):
        return self.trials

    def to_record(self):
        from dataclasses import fields
        result={f.name:getattr(self,f.name) for f in fields(self) if f.name!="capability"}
        result["capability"]=self.capability.to_json() if self.capability else None
        result["capability_id"]=self.capability.id if self.capability else None
        result["scope"]="training-only behavior pruning; not semantic equivalence or proof of general-purpose discovery"
        return result


def _interleave(streams):
    active=deque(iter(s) for s in streams)
    while active:
        stream=active.popleft()
        item=next(stream,None)
        if item is not None:
            yield item
            active.append(stream)


def _unary_wrappers(features):
    # Bind the operator in its own generator invocation. Creating generator
    # expressions in a loop can otherwise accidentally reuse the final op.
    def stream(op):
        for candidate in features:
            yield Expr.call(op,candidate.expr)
    return _interleave(stream(op) for op in _UNARY)


def _key(values):
    if not all(map(math.isfinite,values)):
        return None
    # A rounded signature is ONLY a proposal index. Feature dedup below uses
    # exact observed training columns, and actual candidate scoring decides.
    return tuple(round(value,10) for value in values)


def _finite_transform(a,b,operation):
    try:
        values=tuple(operation(x,y) for x,y in zip(a,b,strict=True))
    except (ArithmeticError,ValueError):
        return None
    return values if all(map(math.isfinite,values)) else None


def _binary_valid(op,left,right):
    if left==right and op in ("sub","div","min","max"):
        return False
    if right.kind=="const":
        if right.value==0 and op in ("add","sub","mul","div"):
            return False
        if right.value==1 and op in ("mul","div"):
            return False
    if left.kind=="const" and left.value==0 and op in ("add","mul"):
        return False
    return not (left.kind==right.kind=="const")


def _shallow(variables,neutrals):
    def stream(op):
        if op in _UNARY:
            for x in variables:
                yield Expr.call(op,x)
            return
        if op=="mul":
            pairs=_interleave((((v,v) for v in variables),combinations(variables,2)))
        elif op in COMMUTATIVE:
            pairs=combinations(variables,2)
        else:
            pairs=((x,y) for x,y in product(variables,repeat=2) if x!=y)
        for x,y in pairs:
            yield Expr.call(op,x,y)
        # Low-order constants are generic neutral/threshold atoms, not
        # task-specific coefficients. Data-fitted coefficients are separate.
        for x,y in product(variables,neutrals):
            if _binary_valid(op,x,y):
                yield Expr.call(op,x,y)
            if op not in COMMUTATIVE and _binary_valid(op,y,x):
                yield Expr.call(op,y,x)
    return _interleave(stream(op) for op in OP_ARITY)


@dataclass(frozen=True,slots=True)
class _InverseGoal:
    op: str
    phase: tuple[float,...]
    offset: Expr | None
    mode: str

    def proposal(self,expr):
        core=Expr.call(self.op,expr)
        if self.offset is None:
            return core
        if self.mode=="add":
            return Expr.call("add",core,self.offset)
        if self.mode=="sub":
            return Expr.call("sub",core,self.offset)
        return Expr.call("sub",self.offset,core)

    def matches(self,values):
        eps=1e-8
        if self.op=="abs":
            return all(abs(x-p)<=eps or abs(x+p)<=eps
                       for x,p in zip(values,self.phase,strict=True))
        if self.op=="tanh":
            return all(abs(x-p)<=eps for x,p in zip(values,self.phase,strict=True))
        # Trigonometric inverse images have multiple branches. Test the
        # mathematical equivalence classes rather than using a learned label
        # or assuming principal inverse input globally.
        def equivalent(x,p):
            delta=x-p
            return math.isfinite(delta) and abs(math.remainder(delta,math.tau))<=eps
        if self.op=="sin":
            return all(equivalent(x,p) or equivalent(x,math.pi-p)
                       for x,p in zip(values,self.phase,strict=True))
        if self.op=="cos":
            return all(equivalent(x,p) or equivalent(x,-p)
                       for x,p in zip(values,self.phase,strict=True))
        return False


def _inverse_goals(values,offset=None,mode="direct"):
    if values is None:
        return ()
    result=[]
    if all(v>=0 for v in values):
        result.append(_InverseGoal("abs",tuple(values),offset,mode))
    if all(-1<v<1 for v in values):
        result.append(_InverseGoal("tanh",tuple(map(math.atanh,values)),offset,mode))
    if all(-1<=v<=1 for v in values):
        result.append(_InverseGoal("sin",tuple(map(math.asin,values)),offset,mode))
        result.append(_InverseGoal("cos",tuple(map(math.acos,values)),offset,mode))
    return tuple(result)


class _Search:
    def __init__(self,rows,targets,names,budget,max_nodes,node_budget,tolerance):
        self.rows,self.targets,self.names=rows,targets,names
        self.budget,self.max_nodes,self.node_budget,self.tolerance=budget,max_nodes,node_budget,tolerance
        self.max_generated=max(80,min(300000,budget*60))
        self.cache=_TrainingColumns(rows,{})
        self.best=None
        self.seen=set()
        self.behaviors={}
        self.fingerprints={}
        self.lower_masks={}
        self.upper_masks={}
        self.train_corr={}
        self.goals=[]
        self.trials=self.generated=self.invalid=self.struct_dups=self.behavior_dups=0
        self.nodes=self.coefficients=self.residual_probes=self.coverage_probes=0
        self.inverse_probes=self.inverse_proposals=0
        self.ops=Counter()
        self.stages=[]
        self.stage_start=None
        self.base_cols=[]
        self.goal_ready=False

    def ready(self):
        return (self.trials<self.budget and self.nodes<self.node_budget
                and self.generated<self.max_generated
                and (self.best is None or self.best.loss>self.tolerance))

    def begin(self,name):
        self.stage_start=(name,self.trials,self.generated,self.nodes,process_time(),perf_counter())

    def end(self):
        name,trials,generated,nodes,cpu,wall=self.stage_start
        self.stages.append({"stage":name,"trials":self.trials-trials,
                            "generated_candidates":self.generated-generated,
                            "expanded_nodes":self.nodes-nodes,
                            "cpu_seconds":process_time()-cpu,"wall_seconds":perf_counter()-wall})

    def corr(self,c):
        token=c.expr.digest()
        if token not in self.train_corr:
            self.train_corr[token]=_correlation(c,self.targets)
        return self.train_corr[token]

    def score(self,expr,*,expand=True,infer=True):
        if not self.ready():
            return None
        self.generated+=1
        ident=expr.digest()
        if ident in self.seen:
            self.struct_dups+=1
            return None
        count=expr.size()
        if count>self.max_nodes or count+self.nodes>self.node_budget:
            return None
        self.seen.add(ident)
        self.trials+=1
        self.nodes+=count
        self.ops[expr.name if expr.kind=="op" else expr.kind]+=1
        try:
            pred=self.cache.predict(expr)
            error=_mse(pred,self.targets)
        except (ArithmeticError,ValueError):
            error=math.inf
        if not math.isfinite(error):
            self.invalid+=1
            return None
        candidate=_Candidate(expr,pred,error,count)
        if self.best is None or (error,count,ident)<(self.best.loss,self.best.size,self.best.expr.digest()):
            self.best=candidate
        if not expand:
            return candidate
        old=self.behaviors.get(pred)
        if old is not None:
            self.behavior_dups+=1
            if (old.size,old.expr.digest())<=(candidate.size,ident):
                return candidate
        self.behaviors[pred]=candidate
        key=_key(pred)
        previous=self.fingerprints.get(key)
        if previous is None or (candidate.size,ident)<(previous.size,previous.expr.digest()):
            self.fingerprints[key]=candidate
        # Monotonic partial coverage lets a hidden unclipped branch remain useful.
        # The bitset is not a complete scored expression or validation promise.
        low=high=True
        mask=0
        eps=1e-9
        for i,(a,b) in enumerate(zip(pred,self.targets,strict=True)):
            low &= a<=b+eps
            high &= a>=b-eps
            if abs(a-b)<=eps:
                mask|=1<<i
        if infer and self.ready():
            self.infer_from(candidate,mask,low,high)
        for eligible,table in ((low,self.lower_masks),(high,self.upper_masks)):
            if eligible:
                previous=table.get(mask)
                if previous is None or candidate.size<previous.size:
                    table[mask]=candidate
        return candidate

    def infer_from(self,candidate,mask,low,high):
        pred=candidate.predictions
        expr=candidate.expr
        # Inverse residual lookups are over already evaluated columns. Exact
        # collisions may propose a new expression; only scoring can accept it.
        for op,reverse,fn in (
            ("add",False,lambda y,p:y-p),
            ("sub",False,lambda y,p:p-y),
            ("sub",True,lambda y,p:y+p),
            ("mul",False,lambda y,p:y/p),
            ("div",False,lambda y,p:p/y),
            ("div",True,lambda y,p:y*p),
        ):
            if not self.ready():
                return
            self.residual_probes+=1
            residual=_finite_transform(self.targets,pred,fn)
            other=self.fingerprints.get(_key(residual)) if residual is not None else None
            if other is not None:
                a,b=(other.expr,expr) if reverse else (expr,other.expr)
                if _binary_valid(op,a,b):
                    self.score(Expr.call(op,a,b),infer=False)
        # max/min of compatible partial branches: no uncharged L2 scoring of
        # hypothetical pairs, merely a coverage constraint on paid columns.
        if mask:
            full=(1<<len(self.rows))-1
            for eligible,table,op in ((low,self.lower_masks,"max"),(high,self.upper_masks,"min")):
                if not eligible or not self.ready():
                    continue
                matches=[]
                for other_mask,peer in table.items():
                    self.coverage_probes+=1
                    if other_mask|mask==full:
                        matches.append(peer)
                if matches:
                    peer=min(matches,key=lambda c:(c.size,c.expr.digest()))
                    self.score(Expr.call(op,expr,peer.expr),infer=False)
        # Small bounded backward unary goals (direct or additive residual).
        # They constrain candidate input columns, then score the forward AST.
        if self.goal_ready and candidate.size<=7:
            for goal in self.goals:
                if not self.ready():
                    return
                self.inverse_probes+=1
                if goal.matches(pred):
                    self.inverse_proposals+=1
                    self.score(goal.proposal(expr),infer=False)

    def affine(self,cols,targets=None,wrap=None):
        if not self.ready() or not cols:
            return None
        self.coefficients+=1
        try:
            expr=_affine(cols,self.targets if targets is None else targets)
        except (ArithmeticError,ValueError):
            return None
        if wrap:
            expr=Expr.call(wrap,expr)
            self.inverse_proposals+=1
        return self.score(expr,expand=wrap is not None)

    def inverse_targets(self):
        # Inverse regression is only a principal-branch proposal. It can be
        # incorrect outside observed inputs and must face the same validation.
        ys=self.targets
        if all(-1<y<1 for y in ys):
            yield "tanh",tuple(map(math.atanh,ys))
        if all(-1<=y<=1 for y in ys):
            yield "sin",tuple(map(math.asin,ys))
            yield "cos",tuple(map(math.acos,ys))

    def seed(self):
        self.begin("seed")
        self.score(Expr.const(_mean(self.targets)))
        for name in self.names:
            c=self.score(Expr.var(name))
            if c is not None:
                self.base_cols.append(c)
        for n in (0,1):
            self.score(Expr.const(n))
        self.goals.extend(_inverse_goals(self.targets))
        # One additive outer layer, over at most eight declared raw inputs.
        # Never learn these targets from validation. Bounded branching is
        # important for wide tables.
        for col in self.base_cols[:8]:
            for mode,fn in (("add",lambda y,p:y-p),("sub",lambda y,p:y+p),
                            ("reverse_sub",lambda y,p:p-y)):
                self.goals.extend(_inverse_goals(
                    _finite_transform(self.targets,col.predictions,fn),col.expr,mode))
        self.goal_ready=True
        self.affine(self.base_cols)
        for op,goal in self.inverse_targets():
            if not self.ready():
                break
            self.affine(self.base_cols,goal,op)
        self.end()

    def coverage(self,c):
        return sum(abs(a-b)<=1e-9 for a,b in zip(c.predictions,self.targets,strict=True))

    def useful(self):
        return [c for c in self.behaviors.values() if c.expr.kind!="const"]

    def breadth(self,only_binary=False):
        # Cover each primitive class and diversify by actual variable sets.
        groups=defaultdict(list)
        for c in self.useful():
            if c.expr.kind!="op" or (only_binary and (OP_ARITY[c.expr.name]!=2 or c.size!=3)):
                continue
            groups[c.expr.name].append(c)
        streams=[]
        for op in OP_ARITY:
            ranked=sorted(groups.get(op,()),key=lambda c:(
                c.size,-len({p.name for p in c.expr.args if p.kind=="var"}),
                -self.corr(c),c.expr.digest()))
            if ranked:
                streams.append(ranked)
        return tuple(_interleave(streams))

    def frontier(self):
        cols=self.useful()
        if not cols:
            return ()
        ranked=sorted(cols,key=lambda c:(c.loss,c.size,c.expr.digest()))
        related=sorted(cols,key=lambda c:(-self.corr(c),c.size,c.expr.digest()))
        covered=sorted(cols,key=lambda c:(-self.coverage(c),c.size,c.loss,c.expr.digest()))
        if self.best:
            residual=tuple(y-p for y,p in zip(self.targets,self.best.predictions,strict=True))
            residual_ranks=sorted(cols,key=lambda c:(
                -_correlation(c,residual),c.size,c.expr.digest()))
        else:
            residual_ranks=related
        structural=self.breadth()
        # Multiple bounded Pareto-like views; low standalone MSE alone does
        # not control which intermediate forms survive.
        selected=tuple(dict.fromkeys(c.expr for c in (
            *ranked[:6],*related[:6],*covered[:6],*residual_ranks[:6],*structural[:12])))
        return selected[:24]

    def regress(self,limit):
        if not self.ready():
            return
        cols=self.useful()
        if not cols:
            return
        ranked=sorted(cols,key=lambda c:(-self.corr(c),c.size,c.expr.digest()))
        selected=[]
        residual=self.targets
        seen_sets=set()
        # True residual pursuit: refit a small chosen basis, then compute the
        # residual of THAT readout, not a different global best candidate.
        for _ in range(min(5,len(ranked))):
            if not self.ready() or self.trials>=limit:
                return
            available=[c for c in ranked[:48] if c not in selected]
            if not available:
                return
            scored=[(_correlation(c,residual),c) for c in available]
            association,chosen=max(scored,key=lambda item:(item[0],-item[1].size))
            if association<1e-10:
                break
            selected.append(chosen)
            identity=tuple(sorted(x.expr.digest() for x in selected))
            if identity in seen_sets:
                break
            seen_sets.add(identity)
            fitted=self.affine(selected)
            if fitted is not None:
                residual=tuple(y-p for y,p in zip(self.targets,fitted.predictions,strict=True))
        if self.ready() and self.trials<limit:
            # A weak standalone nonlinear feature can combine with otherwise
            # useful raw columns; evaluate a bounded small alternate readout.
            nonlinear=next((c for c in ranked if c.expr.kind=="op"),None)
            if nonlinear is not None and nonlinear not in self.base_cols:
                self.affine([*self.base_cols,nonlinear])

    def deep_stream(self,frontier,atoms):
        def stream(op):
            if op in _UNARY:
                for x in frontier:
                    yield Expr.call(op,x)
                return
            def terms(x):
                for y in atoms:
                    if _binary_valid(op,x,y):
                        yield Expr.call(op,x,y)
                    if op not in COMMUTATIVE and _binary_valid(op,y,x):
                        yield Expr.call(op,y,x)
            yield from _interleave(terms(x) for x in frontier)
        return _interleave(stream(op) for op in OP_ARITY)

    def run(self, joint=False, priors=(), nested=False,deep=False,protect=False):
        if joint:
            from .joint import propose
            propose(self, priors=priors, protect=protect)
            if not self.ready():
                return
        if deep:
            from .deep import refine_deep
            refine_deep(self)
            if not self.ready():
                return
        if nested:
            from .nested import refine
            refine(self)
            if not self.ready():
                return
        self.seed()
        variables=tuple(Expr.var(name) for name in self.names)
        neutrals=(Expr.const(0),Expr.const(1))
        self.begin("shallow")
        limit=max(self.trials+1,int(self.budget*.46))
        for expr in _shallow(variables,neutrals):
            if not self.ready() or self.trials>=limit:
                break
            self.score(expr)
        self.end()
        self.begin("first_readout")
        self.regress(min(self.budget,self.trials+max(2,self.budget//24)))
        self.end()
        # Broad unary wrapping of paid binary features; includes weak
        # individual predictors and does not presuppose a particular formula.
        self.begin("unary_cover")
        binary=self.breadth(only_binary=True)
        limit=max(self.trials+1,int(self.budget*.73))
        for expr in _unary_wrappers(binary):
            if not self.ready() or self.trials>=limit:
                break
            self.score(expr)
        self.end()
        self.begin("second_readout")
        self.regress(min(self.budget,self.trials+max(2,self.budget//24)))
        self.end()
        for depth in range(3):
            if not self.ready():
                break
            self.begin(f"compositions_{depth+1}")
            before=self.trials
            frontier=self.frontier()
            atoms=tuple(dict.fromkeys((*variables,*neutrals,*frontier)))
            limit=min(self.budget,self.trials+max(1,(self.budget-self.trials+1)//(3-depth)))
            for expr in self.deep_stream(frontier,atoms):
                if not self.ready() or self.trials>=limit:
                    break
                self.score(expr)
            self.end()
            if before==self.trials:
                break
            self.begin(f"readout_{depth+1}")
            self.regress(min(self.budget,self.trials+max(1,(self.budget-self.trials)//5)))
            self.end()


def fit_structure(rows,targets,*,budget,validation_rows=None,validation_targets=None,
                  tolerance=1e-8,max_nodes=64,expanded_node_budget=None,
                  evidence=None,train_ids=None,validation_ids=None,joint=False,priors=(),nested=False,deep=False,protect=False,
                  growth_budget=0, reserve=None, edits=None):
    """Search an independent scalar task using the experimental scheduler.

    Candidate budget counts training score attempts including invalid ones;
    expanded_node_budget charges the whole candidate expression at each
    attempt, irrespective of caching. Default B*max_nodes matches the
    theoretical maximum of the existing fixed search. Report actual cached
    node-row visits and total CPU/wall separately. Stronger node ceilings are
    explicit additional restrictions, not automatically comparable to fixed.
    """
    started,wall=process_time(),perf_counter()
    if type(budget) is not int or not 1<=budget<=4096:
        raise ValueError("bounded candidate budget must be in [1,4096]")
    if type(max_nodes) is not int or not 1<=max_nodes<=128:
        raise ValueError("invalid expanded expression limit")
    if expanded_node_budget is None:
        expanded_node_budget=budget*max_nodes
    if type(expanded_node_budget) is not int or not 1<=expanded_node_budget<=budget*max_nodes:
        raise ValueError("invalid aggregate expanded node budget")
    tolerance=_number(tolerance)
    if tolerance<0:
        raise ValueError("negative tolerance")
    rows,targets,names=_data(rows,targets)
    # Retained training columns must be explicitly bounded. All requested
    # contexts remain intact; reject a larger workload rather than truncating.
    if budget*len(rows)>2_000_000:
        raise ValueError("training column storage bound exceeded")
    if (validation_rows is None)!=(validation_targets is None):
        raise ValueError("supply both validation rows and targets")
    vr,vy=(),()
    if validation_rows is not None:
        vr,vy,vnames=_data(validation_rows,validation_targets)
        if len(vr)<2 or names!=vnames:
            raise ValueError("independent validation needs matching schema and two rows")
    if evidence is not None:
        if not isinstance(evidence,EvidenceLedger) or train_ids is None or (vr and validation_ids is None):
            raise ValueError("explicit sample identities required for the evidence ledger")
        evidence.reserve(train_ids,rows,targets,validation_ids or (),vr,vy)
    elif train_ids is not None or validation_ids is not None:
        raise ValueError("sample identities require an evidence ledger")
    else:
        val=[tuple(row.items()) for row in vr]
        if len(val)!=len(set(val)) or set(val)&{tuple(row.items()) for row in rows}:
            raise ValueError("duplicate or exposed validation inputs")
    search=_Search(rows,targets,names,budget,max_nodes,expanded_node_budget,tolerance)
    if type(protect) is not bool or (protect and not joint):
        raise ValueError("protected transfer requires joint search")
    if type(joint) is not bool or type(priors) is not tuple or len(priors)>(36 if protect else 12) or (priors and not joint):
        raise ValueError("invalid joint search options")
    for expr in priors:
        if not isinstance(expr,Expr) or expr.size()>max_nodes:
            raise ValueError("invalid prior")
        expr.validate(allowed_vars=names)
    if type(nested) is not bool or (nested and not joint):
        raise ValueError("nested refinement requires joint search")
    if type(deep) is not bool or (deep and not nested):
        raise ValueError("deep refinement requires nested search")
    if (type(growth_budget) is not int or not 0<=growth_budget<=512
            or (growth_budget and not deep)):
        raise ValueError("graph growth requires deep search and 0..512 extra trials")
    if edits is not None and (reserve is None or type(edits) is not tuple or len(edits)!=5
                              or not all(type(op) is str for op in edits)
                              or set(edits)!={"sin","cos","tanh","abs","mul"}):
        raise ValueError("edit priorities must permute the five bounded operations")
    if reserve is not None:
        if (type(reserve) is not tuple or len(reserve)>192 or not protect or
                budget<2 or growth_budget or expanded_node_budget!=budget*max_nodes):
            raise ValueError("reserve requires protected search and one full score")
        for prior in reserve:
            if not isinstance(prior,Expr) or prior.size()>max_nodes:
                raise ValueError("invalid reserve feature")
            prior.validate(allowed_vars=names)
        search = _Search(rows,targets,names,budget-1,max_nodes,(budget-1)*max_nodes,tolerance)
    if growth_budget or reserve is not None:
        # Both paths materialize many columns on the same normalized rows.
        from .residual_graph import _VectorColumns, extend
        search.cache = _VectorColumns(rows,{})
    search.run(joint,priors,nested,deep,protect)
    if reserve is not None:
        from .generation_policy import reserve_fit
        search.budget = search.trials+1
        search.node_budget = search.nodes+max_nodes
        search.max_generated = search.generated+1
        reserve_fit(search,reserve,edits=edits)
    if growth_budget:
        extend(search,growth_budget)
        expanded_node_budget += growth_budget*max_nodes
    best=search.best
    cap=Capability(names,best.expr) if best is not None else None
    loss=best.loss if best is not None else None
    reason=("fitted" if best and loss<=tolerance else
            "candidate_budget" if search.trials>=budget else
            "node_budget" if search.nodes>=expanded_node_budget else
            "generation_budget" if search.generated>=search.max_generated else "exhausted")
    # No test data influenced the search or candidate selection.
    validation_loss=None
    evaluated=validation_nodes=0
    status="proposed" if cap is not None else "abstain"
    vs,vw=process_time(),perf_counter()
    if cap is not None and vr:
        pred=[]
        try:
            for row in vr:
                evaluated+=1
                validation_nodes+=best.size
                pred.append(_number(cap.expr.evaluate(row)))
            error=_mse(pred,vy)
            validation_loss=error if math.isfinite(error) else None
        except (ArithmeticError,ValueError):
            pass
        status=("admitted" if validation_loss is not None
                and loss<=tolerance and validation_loss<=tolerance else "rejected")
    vc,vwall=process_time()-vs,perf_counter()-vw
    return StructureResult(cap,loss,validation_loss,status,search.trials,search.generated,
                           search.invalid,search.struct_dups,search.behavior_dups,
                           search.nodes,expanded_node_budget,search.trials*len(rows),
                           search.nodes*len(rows),search.cache.node_rows,search.cache.hits,
                           search.coefficients,search.residual_probes,search.coverage_probes,
                           search.inverse_probes,search.inverse_proposals,dict(search.ops),
                           evaluated,validation_nodes,process_time()-started,perf_counter()-wall,
                           vc if vr else 0.0,vwall if vr else 0.0,reason,tuple(search.stages))
