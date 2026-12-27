"""Regression tests for the opt-in numerical research paths. Standard library only."""
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from ywm_research.birth import _TrainingColumns
from ywm_research.bounded_structure import fit_structure
from ywm_research.generation_policy import Policy, variations
from ywm_research.interventions import discover_interventions
from ywm_research.joint_transfer import Proposal, TransferStudy
from ywm_research.residual_graph import _VectorColumns
from ywm_research.structure import Expr, OPS, _abstract
from ywm_research.world import Observation, Value, World


def cases(fn,seed=411):
    rng = random.Random(seed)
    rows = [dict(zip('abcd',[rng.uniform(-1.7,1.7) for _ in range(4)])) for _ in range(80)]
    return [(row,fn(**row)) for row in rows]


def fit(data,extra=256,corrupt=False,**kwargs):
    x,y = zip(*data[:48])
    vx,vy = zip(*data[48:])
    return fit_structure(x,y,budget=256,joint=True,nested=True,deep=True,
                         validation_rows=vx,validation_targets=[v+int(corrupt) for v in vy],
                         growth_budget=extra,**kwargs)


def signal(a,b,c,d):
    return .73*math.sin(a*b+.43*c)/(1+.76*d*d)+c


class GraphTests(unittest.TestCase):
    def test_scalar_parity_and_failure_accounting(self):
        rows = [dict(x=1.,y=2.),dict(x=1e250,y=0.),dict(x=0.,y=-2.)]
        x,y = map(Expr.var,'xy')
        exprs = [Expr.call(op,*[x,y][:n]) for op,(n,_) in OPS.items()]
        exprs.append(Expr.call('mul',x,x))
        def evaluate(cls):
            cache = cls(rows,{})
            for expr in exprs*2:
                try:
                    result = tuple(v.hex() for v in cache.predict(expr))
                except ValueError:
                    result = None
                yield result,cache.hits,cache.node_rows
        self.assertEqual(list(evaluate(_VectorColumns)),list(evaluate(_TrainingColumns)))

    def test_full_prefix_is_protected(self):
        data = cases(lambda a,b,c,d:math.sin(a*b+.25*c)+d)
        a,b = fit(data,0),fit(data)
        self.assertEqual(a.status,'admitted')
        self.assertEqual((a.capability.id,a.trials,a.execution_node_rows),
                         (b.capability.id,b.trials,b.execution_node_rows))
        self.assertNotIn('residual_graph',[s['stage'] for s in b.stages])

    def test_rejected_edit_is_rolled_back(self):
        data = cases(lambda a,b,c,d:math.sin(a*b+c*d)+math.cos(a-b)+math.tanh(c+d))
        a,b = fit(data,0),fit(data,1)
        self.assertEqual(a.status,'rejected')
        self.assertEqual((a.capability.id,a.train_loss),(b.capability.id,b.train_loss))
        self.assertLessEqual(b.trials,257)
        self.assertFalse(b.stages[-1]['accepted'])

    def test_gate_and_independent_veto(self):
        data = cases(signal)
        a,b = fit(data),fit(data,corrupt=True)
        self.assertEqual((a.status,b.status),('admitted','rejected'))
        self.assertTrue(a.stages[-1]['accepted'])
        self.assertEqual((a.capability.id,a.trials),(b.capability.id,b.trials))
        self.assertGreater(a.stages[-1]['gates'],0)
        self.assertLessEqual(a.trials,512)
        self.assertLessEqual(a.expanded_nodes,64*a.trials)
        self.assertEqual(sum(s['trials'] for s in a.stages),a.trials)

    def test_additive_second_branch(self):
        r = fit(cases(lambda a,b,c,d:math.cos(a-.54*c)+.8*math.sin(d+a*b)))
        self.assertEqual(r.status,'admitted')
        self.assertGreater(r.stages[-1]['splits'],0)

    def test_invalid_options(self):
        for extra in (True,-1,513,1.5):
            with self.assertRaises(ValueError):
                fit(cases(signal),extra)
        for args in (dict(growth_budget=1),dict(reserve=()),dict(joint=True,protect=True,reserve=(1,))):
            with self.assertRaises(ValueError):
                fit_structure([dict(x=1.)],[1.],budget=4,**args)

    def test_cli_publish_reload_and_predict(self):
        def invoke(*args):
            return json.loads(subprocess.check_output([sys.executable,'-E','-S','-B',
                              '-m','ywm_research',*map(str,args)]))
        data = cases(signal)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for role,group in [('train',data[:48]),('validation',data[48:72]),('query',data[72:])]:
                observations = []
                for i,(row,target) in enumerate(group):
                    key = f'{role}-{i}'
                    features = dict(row) if role=='query' else dict(row,y=target)
                    attrs = {k:Value('number',v,'1') for k,v in features.items()}
                    observations.append(Observation(key,key,'numeric','sample',0,attrs))
                (root/(role+'.jsonl')).write_text(World('numeric',observations).to_jsonl())
            store = root/'db.sqlite'
            args = ('learn','--store',store,'--context','signal','--source','offline',
                    '--train',root/'train.jsonl','--validation',root/'validation.jsonl',
                    '--features',*'abcd','--target','y','--budget',256,'--schedule','deep',
                    '--growth-budget',256)
            result = invoke(*args)
            self.assertTrue(result['published'])
            self.assertTrue(result['candidate_resources']['residual_graph']['accepted'])
            self.assertTrue(invoke(*args)['replayed'])
            preds = invoke('predict','--store',store,'--release',result['release_id'],
                           '--observations',root/'query.jsonl')['predictions']
            for i,(_,target) in enumerate(data[72:]):
                self.assertAlmostEqual(preds[f'query-{i}'],target,7)


class TransferTests(unittest.TestCase):
    def test_reserve_one_forward_score_and_veto(self):
        a,b = map(Expr.var,'ab')
        prior = Expr.call('tanh',Expr.call('mul',a,Expr.call('sin',Expr.call('mul',a,b))))
        rng = random.Random(14)
        rows = [dict(a=rng.uniform(-2,2),b=rng.uniform(-2,2)) for _ in range(52)]
        y = [prior.evaluate(r)+.37*r['b'] for r in rows]
        def attempt(offset):
            return fit_structure(rows[:32],y[:32],budget=65,joint=True,protect=True,
                validation_rows=rows[32:],validation_targets=[v+offset for v in y[32:]],reserve=(prior,))
        first,second = attempt(0),attempt(1)
        self.assertEqual(first.status,'admitted')
        self.assertEqual(second.status,'rejected')
        self.assertEqual(first.capability.id,second.capability.id)
        self.assertEqual(first.stages[-1]['stage'],'reserve')
        self.assertEqual(first.stages[-1]['trials'],1)
        self.assertLessEqual(first.trials,65)

    def test_delayed_credit_only_from_prior_verified_lineage(self):
        policy = Policy()
        x = Expr.var('x')
        prior = Proposal(Expr.call('sin',x),'older','sin')
        module = SimpleNamespace(capability=_abstract(prior.feature)[0])
        child = Proposal(Expr.call('cos',prior.feature),module.capability.id,'cos')
        policy.advance([('a',prior,True),('b',child,True)],(module,))
        self.assertFalse(policy.delayed)
        policy.advance([('b',child,False)],())
        self.assertFalse(policy.delayed)
        policy.advance([('b',child,True)],())
        self.assertEqual(policy.delayed,{'a':.25})
        self.assertTrue(any(p.other for p in variations([prior,child])))

    def test_replay_across_restart_cannot_hide_in_an_unused_input(self):
        from ywm_research.recursive_store import advance
        def batch(name, indices, seed):
            rng = random.Random(seed)
            cases = [(dict(x=i/13,unused=rng.random()),i*i/169) for i in indices]
            return [(name,name,cases[:20],cases[20:])]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"study.db"
            options = dict(names=["x","unused"],budget=65)
            first = advance(path,batch("one",range(30),1011),**options)
            self.assertTrue(first["reports"][0]["verified"])
            options["expected"] = first["digest"]
            for indices in ([*range(30,50),*range(10)],range(20,50)):
                with self.assertRaisesRegex(ValueError,"overlapping effective inputs"):
                    advance(path,batch("two",indices,1031),**options)
            second = advance(path,batch("two",range(30,60),1031),**options)
            self.assertEqual(second["generation"],2)

    def test_replayed_source_is_transactional(self):
        rng = random.Random(70)
        data = [(dict(x=v),v*v) for v in (rng.random() for _ in range(40))]
        task = ('id','family',data[:30],data[30:])
        for mode in ('sketch','context','graph','reserve'):
            study = TransferStudy(('x',),mode=mode)
            self.assertTrue(study.generation([task])[0]['verified'])
            before = repr(vars(study))
            with self.assertRaises(ValueError):
                study.generation([task])
            self.assertEqual(before,repr(vars(study)))


def paired(seed,shift=0.,simple=False):
    rng = random.Random(seed)
    rows = []
    for i in range(32):
        key = f'{seed}/{i}'
        x,k = rng.uniform(-2,2),rng.uniform(-2,2)
        for arm in ('control','treatment'):
            u = x+(rng.uniform(.2,1.2) if arm=='treatment' else 0.)
            noise = rng.gauss(0,1)
            y = (u*k if simple else math.cos(u*k))+(1.8+shift)*noise
            for t,values in enumerate(((u,k,k*k,x*x),(rng.random(),rng.random(),y,noise))):
                attrs = {name:Value('number',v,'units') for name,v in zip('abcd',values)}
                rows.append(Observation(f'{key}/{arm}/{t}',key,'knowledge',arm,t,attrs))
    return World('knowledge',rows)


class ResponseTests(unittest.TestCase):
    def test_confirmed_responses_unchanged(self):
        worlds = [paired(i,simple=True) for i in range(3)]
        self.assertEqual(discover_interventions(*worlds),discover_interventions(*worlds,grow=True))

    def test_growth_and_final_veto(self):
        a,b,c = map(paired,range(3))
        self.assertEqual(discover_interventions(a,b,c)['confirmed'],0)
        r = discover_interventions(a,b,c,grow=True)
        hit, = [z for z in r['responses'] if z['confirmed']]
        self.assertAlmostEqual(hit['ratio'],1.8)
        self.assertEqual((hit['changed'],hit['left'],hit['right']),('a','c','d'))
        self.assertLessEqual(hit['growth_columns'],92)
        shifted = discover_interventions(a,b,paired(2,.4),grow=True)
        self.assertEqual(shifted['confirmed'],0)
        self.assertIn(hit['expression'],[z.get('expression') for z in shifted['responses']])
        for opts in ({'grow':True},{'grow':1}):
            with self.assertRaises(ValueError):
                discover_interventions(a,b,a,**opts)


class RecursiveTests(unittest.TestCase):
    @staticmethod
    def batch(turn,corrupt=False):
        rng = random.Random(445+turn)
        for j in range(3):
            rows = []
            for i in range(44):
                a,b = rng.uniform(-2,2),rng.uniform(-2,2)
                x = abs(a-b)
                if turn>0:
                    x = math.sin(math.cos(x))
                if turn>1:
                    x = math.tanh(x)
                rows.append((dict(u=a,v=b),x+.57*(a,b,b*b)[j]+int(corrupt and i>=32)))
            yield f'{turn}/{j}',f'family{j}',rows[:32],rows[32:]

    @staticmethod
    def sparse(seed, family, fn, offset=0, *, corrupt=False):
        rng = random.Random(seed)
        rows = []
        for i in range(44):
            a,b = [rng.uniform(-1.8,1.8) for _ in range(2)]
            y = fn(a,b) + .57*(a,b)[offset] + int(corrupt and i>=32)
            rows.append((dict(u=a,v=b),y))
        return str(seed),family,rows[:32],rows[32:]

    def test_sparse_evidence_survives_restart_and_records_exact_parents(self):
        from ywm_research.recursive_store import advance
        root = lambda a,b: abs(a-b)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"generations.db"
            opts = dict(names=["u","v"],budget=65)
            for i in range(2):
                r = advance(path,[self.sparse(402+i,"ab"[i],root,i)],**opts)
                self.assertTrue(r["reports"][0]["verified"])
                self.assertEqual((r["primary"],r["supplement"]),([],[]))
                opts["expected"] = r["digest"]
            task = self.sparse(404,"c",lambda a,b: math.sin(math.cos(root(a,b))))
            r = advance(path,[task],**opts)
            row = r["reports"][0]
            self.assertTrue(row["verified"])
            self.assertTrue(row["screening"]["shared"])
            for source in r["shared_sources"]:
                self.assertEqual(set(source["sources"]),{"402","403"})
                self.assertEqual(set(source["families"]),{"a","b"})
            self.assertLessEqual(row["trials"],65)
            self.assertLessEqual(row["screening"]["reserve_columns"],192)
            follow = self.sparse(405,"d",root)
            self.assertEqual(advance(path,[follow],names=["u","v"],budget=65,
                                     expected=r["digest"])["generation"],4)

    def test_shared_program_credits_both_domains(self):
        study = TransferStudy(("u","v"),mode="recursive")
        schema = {"u":"1","v":"1"}
        root = lambda a,b: abs(a-b)
        for i,domain in enumerate(("inventory","knowledge")):
            study.domain(domain,schema,[self.sparse(402+i,"ab"[i],root,i)],budget=65)
        task = self.sparse(404,"c",lambda a,b: math.sin(math.cos(root(a,b))))
        row, = study.domain("puzzle",schema,[task],budget=65)
        self.assertTrue(row["verified"])
        self.assertEqual(row["parent_domains"],["inventory","knowledge"])

    def test_sparse_evidence_needs_independent_families_and_expires(self):
        root = lambda a,b: abs(a-b)
        for family,corrupt in (("a",False),("b",True)):
            study = TransferStudy(("u","v"),mode="recursive")
            study.generation([self.sparse(402,"a",root)],budget=65)
            study.generation([self.sparse(403,family,root,1,corrupt=corrupt)],budget=65)
            self.assertEqual(study.shared,())
        study = TransferStudy(("u","v"),mode="recursive")
        for i in range(5):
            study.generation([self.sparse(402+i,"a" if not i else "b",root,i%2)],budget=65)
            self.assertEqual(bool(study.shared),0<i<4)
        self.assertEqual(len(study.history),4)

    def test_equivalent_selector_needs_both_terms_and_another_family(self):
        from ywm_research.joint_transfer import _selector_witness, _shared_modules
        from ywm_research.structure import ProgramWitness, ValidationExample
        c = Expr.call
        a,b,z = (Expr.var(k) for k in "abz")
        def evidence(key,family,expr,delta):
            rows = [dict(a=2+i+delta,b=9-2*i+delta,z=i-2) for i in (0,1,3,4)]
            return ProgramWitness(key,family,expr,tuple(
                ValidationExample.from_row(x,expr.evaluate(x)) for x in rows))
        def selectors(left,right):
            return [m for m in _shared_modules(((left,),(right,)),())
                    if m.capability.expr.name in ("min","max")]
        for first,second in (("min","max"),("max","min")):
            negative = c("neg",c(first,a,b))
            implicit = c("add",c("add",b,z),c("add",negative,a))
            explicit = c("add",c(second,a,b),c("mul",z,z))
            w = evidence("one","family1",implicit,0)
            v = evidence("two","family2",explicit,21)
            self.assertTrue(_selector_witness(w).verify())
            self.assertEqual([m.capability.expr.name for m in selectors(w,v)],[second])
            self.assertEqual(selectors(w,evidence("three","family1",explicit,31)),[])
            for expr in (c("add",c("add",a,z),negative),
                         c("add",c("add",a,a),negative),
                         c("add",c("add",a,b),negative)):
                bad = evidence("bad","family1",expr,4)
                self.assertIs(_selector_witness(bad),bad)
                self.assertEqual(selectors(bad,v),[])

    def test_mirrored_selector_is_only_a_proposal(self):
        root = lambda a,b: min(a*a,b*b)
        target = lambda a,b: math.cos(max(a*a,b*b))
        for corrupt in (True,False):
            study = TransferStudy(("u","v"),mode="recursive")
            for i in range(2):
                study.generation([self.sparse(402+i,"ab"[i],root,i)],budget=65)
            task = self.sparse(405,"c",target,corrupt=corrupt)
            before = repr(vars(study))
            with self.assertRaisesRegex(ValueError,"unverified"):
                study.generation([task],budget=65,donors=["not-an-ancestor"])
            self.assertEqual(before,repr(vars(study)))
            row, = study.generation([task],budget=65)
            self.assertTrue(row["screening"]["dual"])
            self.assertEqual(row["verified"],not corrupt)
            if corrupt:
                self.assertEqual(study.history[-1],())

    def test_two_families_required_and_primary_intact(self):
        base = TransferStudy(('u','v'),mode='reserve')
        learned = TransferStudy(('u','v'),mode='recursive')
        for turn in range(3):
            first = base.generation(self.batch(turn),budget=65)
            second = learned.generation(self.batch(turn),budget=65)
            self.assertEqual(base.modules,learned.modules)
            for r in second:
                self.assertTrue(r['verified'])
                self.assertLessEqual(r['trials'],65)
                self.assertLessEqual(r['screening']['reserve_columns'],192)
                self.assertEqual(bool(r['screening']['supplement']),turn==2)
            if turn==1:
                self.assertTrue(learned.supplement)
                self.assertTrue(all(len(m.families)>=2 for m in learned.supplement))
        self.assertFalse(any(r['verified'] for r in first))

    def test_failed_validation_or_single_family_cannot_seed_supplement(self):
        for corrupt in (True,False):
            study = TransferStudy(('u','v'),mode='recursive')
            study.generation(self.batch(0),budget=65)
            batch = [(src,fam if corrupt else 'same',train,val)
                     for src,fam,train,val in self.batch(1,corrupt)]
            results = study.generation(batch,budget=65)
            self.assertTrue(all(r['verified']!=corrupt for r in results))
            self.assertEqual(study.supplement,())
