"""Ephemeral learning across offline numeric tasks with a common scalar schema.

Validate whole programs and mine only their proper subtrees. Inline proposed
features so the ordinary interpreter bills their full expanded size. No module
is installed in durable memory, and no subtree inherits a source label.
"""
from dataclasses import dataclass
from itertools import permutations, combinations_with_replacement
import math
from .joint import _Basis
from .birth import _TrainingColumns
from collections import Counter
from .bounded_structure import fit_structure
from .structure import (Expr, ProgramWitness, ValidationExample, mine_abstractions,
                        _abstract, _nodes)


def _bind(node, mapping):
    if node.kind == "var":
        return mapping[node.name]
    if not node.args:
        return node
    return Expr.call(node.name, *(_bind(x,mapping) for x in node.args))


@dataclass(frozen=True)
class Proposal:
    feature: Expr
    parent: str
    operation: str
    other: str | None = None


def _features(modules, names, scores, limit=12):
    """Interleave parameter bindings. Rank extensions by past training hits."""
    variables = tuple(Expr.var(k) for k in names)
    candidates = {}
    for module in modules[:6]:
        cap = module.capability
        for args in permutations(variables, len(cap.params)):
            node = _bind(cap.expr, dict(zip(cap.params,args)))
            for op in ('mul','sin','cos','tanh','abs'):
                for right in (variables if op == 'mul' else (None,)):
                    expr = Expr.call(op,node,right) if right else Expr.call(op,node)
                    if expr.size() <= 32:
                        candidates.setdefault(expr.digest(), Proposal(expr,cap.id,op))
    def rank(item):
        hits, attempts = scores.get(item.operation, (0,0))
        return -(hits+1)/(attempts+2)
    return tuple(sorted(candidates.values(),key=rank)[:limit])


def _screen(proposals, names, rows, targets):
    """Rank prior extensions by correlation after removing low-order effects.

    No complete predictor or label outside training enters this filter.
    """
    stats = dict(projections=0,orthogonalization_rows=0,dependent=0)
    if not proposals or len(rows)>512:
        return proposals[:12], stats
    basis = _Basis(targets,stats)
    cache = _TrainingColumns(rows,{})
    xs = tuple(map(Expr.var,names))
    terms = [Expr.const(1),*xs]
    terms.extend(Expr.call('mul',a,b) for a,b in combinations_with_replacement(xs,2))
    for expr in terms:
        if len(basis.q)>=len(rows)-3:
            break
        project = basis.project(cache.predict(expr))
        if project:
            basis.append((expr,False),project)
    ranked = []
    for item in proposals:
        try:
            project = basis.project(cache.predict(item.feature))
        except (ArithmeticError,ValueError):
            continue
        if project and math.isfinite(project[2]):
            ranked.append((abs(project[2]),item))
    stats['node_rows'] = cache.node_rows
    return tuple(t[1] for t in sorted(ranked,key=lambda t:-t[0])[:12]),stats


RESERVE_MODES = ("reserve","recursive")
CONTEXT_MODES = ("sketch","context","graph")


class TransferStudy:
    """One declared dimensionless input schema per study, frozen by generation."""
    def __init__(self, names, *, mode="learned"):
        if mode not in ("cold","frozen","static","learned","screened","adaptive","protected","guided",*RESERVE_MODES,*CONTEXT_MODES):
            raise ValueError("unknown transfer arm")
        self.names = tuple(sorted(names))
        if not 1 <= len(self.names) <= 4 or len(set(self.names)) != len(self.names):
            raise ValueError("require one to four distinct variables")
        self.mode = mode
        self.modules = ()
        self.supplement = ()
        self.scores = {}
        self.seen = set()
        self.effective = set()
        self.ids = set()
        self.origins = {}
        self.domains = set()
        if mode in CONTEXT_MODES:
            from .generation_policy import Policy
            self.policy = Policy()

    def domain(self, domain, schema, tasks, *, budget=96):
        """Transfer pure expressions only, never the source field identities.

        Each domain enters once with explicit dimensionless variables. Candidate
        argument permutations are generated before seeing the new labels.
        """
        if domain not in ("inventory","knowledge","puzzle","numeric") or domain in self.domains:
            raise ValueError("require a new offline study domain")
        if (not isinstance(schema,dict) or not 1<=len(schema)<=4 or
                any(not isinstance(key,str) or not key.strip() or key!=key.strip()
                    or unit!="1" for key,unit in schema.items())):
            raise ValueError("require named dimensionless observations")
        original = self.names
        self.names = tuple(sorted(schema))
        try:
            reports = self.generation(tasks,budget=budget)
        finally:
            self.names = original
        for report in reports:
            report["parent_domains"] = sorted({self.origins[k] for k in report["matched_parents"]
                                               if k in self.origins})
        for module in (*self.modules,*self.supplement):
            self.origins.setdefault(module.capability.id,domain)
        self.domains.add(domain)
        return reports

    def generation(self, tasks, *, budget=96):
        """Each task supplies id, source family, train and independent validation."""
        tasks = tuple(tasks)
        if not 1 <= len(tasks) <= 32:
            raise ValueError("invalid generation size")
        screening = self.mode in ("screened","adaptive")
        contextual = self.mode in CONTEXT_MODES
        events = []
        protect = self.mode in ("protected","guided",*RESERVE_MODES) or contextual
        pool = _features(self.modules,self.names,self.scores,96 if contextual else 36 if screening or protect else 12) if self.mode != 'cold' else ()
        if self.mode=="graph":
            from .generation_policy import variations
            pool = variations(pool)
        standby = ()
        if self.mode in RESERVE_MODES:
            from .generation_policy import variations
            standby = variations(pool,depth_first=True)
            if self.supplement:
                previous = {p.feature.digest() for p in standby}
                additions = [p for p in _features(self.supplement,self.names,{},48)
                             if p.feature.digest() not in previous]
                standby = (*standby[:192-len(additions)],*additions)
        admitted, recovered, reports = [], [], []
        counts, wins = Counter(), Counter()
        seen, ids = self.seen.copy(), self.ids.copy()
        effective = self.effective.copy()
        for source,family,train,valid in tasks:
            if source in ids:
                raise ValueError("replayed source")
            ids.add(source)
            train,valid = tuple(train),tuple(valid)
            for row,y in train+valid:
                signature = ValidationExample.from_row(row,y).signature
                if tuple(sorted(row)) != self.names or signature in seen:
                    raise ValueError("overlapping observations or incompatible schema")
                seen.add(signature)
            x,y = zip(*train)
            vx,vy = zip(*valid)
            proposals, cost = _screen(pool,self.names,x,y) if screening else (pool,{})
            if contextual:
                proposals,keys,cost = self.policy.rank(pool,x,y,self.mode!="sketch")
            offered = tuple(p.feature for p in proposals)
            result = fit_structure(x,y,validation_rows=vx,validation_targets=vy,
                                   budget=budget,joint=True,priors=offered,protect=protect,
                                   reserve=tuple(p.feature for p in standby) if self.mode in RESERVE_MODES else None)
            extra = next((s for s in result.stages if s["stage"]=="reserve"),{})
            if self.mode in RESERVE_MODES:
                cost.update(reserve_trials=extra.get('trials',0),
                            reserve_columns=extra.get('screened',0),
                            recovered=extra.get('accepted',False))
            cap = result.capability
            nodes = {node.digest() for node in _nodes(cap.expr)} if cap else set()
            # Feedback for generation policy comes only from the training fit.
            # Only count proposals actually examined by the joint stage.
            stage = next((s for s in result.stages if s["stage"]=="joint"),{})
            if protect:
                cost.update(extra_columns=len(stage.get("prior_digests",())),
                            total_projection_rows=stage.get("orthogonalization_rows",0))
            examined = set(stage.get("prior_digests",()))
            selected = set(stage.get("selected_priors",()))
            matches = [p for p in proposals if p.feature.digest() in (nodes & selected)]
            for p in proposals:
                if p.feature.digest() in examined:
                    if contextual:
                        events.append((keys[p.feature.digest()],p,
                                       p in matches and result.train_loss<=1e-8))
                    counts[p.operation] += 1
                    if p in matches and result.train_loss <= 1e-8:
                        wins[p.operation] += 1
            verified = False
            # A new source or a changed nuisance column cannot create independent
            # evidence. Preserve even failed fits, committing only a whole generation.
            used = {n.name for n in _nodes(cap.expr) if n.kind=='var'} if cap else set()
            projected = [ValidationExample.from_row({k:row[k] for k in used},t).signature
                         for row,t in train+valid] if used else []
            if effective.intersection(projected):
                raise ValueError("overlapping effective inputs in transfer study")
            effective.update(projected)
            if result.status == 'admitted':
                excluded = {ValidationExample.from_row(row,t).signature for row,t in train}
                excluded.update(projected[:len(train)])
                witness = ProgramWitness(source,family,cap.expr,
                    tuple(ValidationExample.from_row(*r) for r in valid),tuple(sorted(excluded)))
                try:
                    witness.verify()
                except ValueError:
                    pass
                else:
                    # Only original protected successes may change the primary
                    # lineage. Supplemental solves cannot displace its modules.
                    if not extra.get("accepted"):
                        admitted.append(witness)
                    elif self.mode=="recursive":
                        recovered.append(witness)
                    verified = True
            if extra.get("accepted"):
                matches = [p for p in standby if p.feature.digest()==extra['prior']
                           and extra['prior'] in nodes]
            if self.mode=="recursive":
                cost['supplement'] = sorted({p.parent for p in matches if extra.get("accepted")
                                             and any(p.parent==m.capability.id for m in self.supplement)})
            reports.append(dict(source=source, capability=cap, verified=verified,
                                trials=result.trials, nodes=result.expanded_nodes, screening=cost,
                                matched_parents=sorted({k for p in matches for k in (p.parent,p.other) if k})))
        modules = ()
        if self.mode != "cold" and not (self.mode=="frozen" and self.ids) and len(admitted) >= 2:
            found = mine_abstractions(admitted)
            roots = {_abstract(w.expr)[0].id for w in admitted}
            modules = tuple(m for m in found if m.capability.id not in roots
                            and m.capability.expr.size()<=28)
        if recovered:
            # A supplemental abstraction needs two independent families and
            # at least one verified rescue. It cannot evict a primary module.
            witnesses = (*admitted,*recovered)
            rescued = {w.source_id for w in recovered}
            excluded = {m.capability.id for m in (*modules,*self.modules)}
            excluded.update(_abstract(w.expr)[0].id for w in witnesses)
            additions = [m for m in mine_abstractions(witnesses)
                         if m.capability.id not in excluded and m.capability.expr.size()<=28
                         and rescued.intersection(m.sources)]
            self.supplement = tuple({m.capability.id:m for m in
                                     (*additions,*self.supplement)}.values())[:6]
        if self.mode in ("learned","adaptive","guided"):
            for op,count in counts.items():
                a,b = self.scores.get(op,(0,0))
                self.scores[op] = a+wins[op],b+count
        if contextual and self.mode!="sketch":
            self.policy.advance(events,modules)
        self.modules = tuple({m.capability.id:m for m in (*modules,*self.modules)}.values())[:12]
        self.seen,self.ids,self.effective = seen,ids,effective
        return tuple(reports)
