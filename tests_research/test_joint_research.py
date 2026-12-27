"""Tests exercise the isolated package and do not import experiment fixtures."""
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from ywm_research.active_demo import make_public_pool, _evaluation_provider
from ywm_research.active_discovery import EXPERIMENTAL_ARM, run_discovery, evaluate_discovery
from ywm_research.bounded_structure import fit_structure
from ywm_research.joint_transfer import TransferStudy
from ywm_research.relation_discovery import discover_relations
from ywm_research.runtime import learn, predict
from ywm_research.structure import Expr
from ywm_research.world import World, Observation, Value
from test_external_growth import world


def data(seed=3):
    rng = random.Random(seed)
    return [dict(zip("abcd",[rng.uniform(-2.,2.) for _ in range(4)])) for _ in range(72)]


def solve(x,y,**options):
    return fit_structure(x[:48],y[:48],validation_rows=x[48:],validation_targets=y[48:],
                         joint=True,budget=256,**options)


class JointTests(unittest.TestCase):
    def test_rational_including_weak_interactions(self):
        x = data()
        y = [(r["a"]*r["b"]-1.3*r["d"])/(3+.5*r["c"]) for r in x]
        f = solve(x,y)
        self.assertEqual(f.status,"admitted")
        self.assertEqual(f.stages[0]["stage"],"joint")
        self.assertGreater(f.stages[0]["orthogonalization_rows"],0)
        self.assertLessEqual(f.capability.expr.cost(),64)
        for r in data(171):
            self.assertAlmostEqual(f.capability.expr.evaluate(r),
                                   (r["a"]*r["b"]-1.3*r["d"])/(3+.5*r["c"]),8)

    def test_rejection_preserves_training_winner_and_denominator(self):
        x = data()
        y = [r["a"]/(1+r["b"]) for r in x]
        f = solve(x,y)
        g = solve(x,y[:48]+[0.]*24)
        self.assertEqual(g.status,"rejected")
        self.assertEqual(f.capability.id,g.capability.id)
        with self.assertRaises((ArithmeticError,ValueError)):
            f.capability.expr.evaluate(dict(x[0],b=-1))

    def test_nested_fit_stays_within_limits(self):
        x = data(42)
        for fn in (math.sin,math.cos,math.tanh):
            y = [fn(t["a"]*t["b"]-.42*t["c"])+.5*t["d"] for t in x]
            f = solve(x,y,nested=True)
            self.assertEqual(f.status,"admitted")
            self.assertLess(f.validation_loss,1e-12)
            self.assertGreater(f.stages[1]["linearizations"],0)
            self.assertEqual(f.trials,sum(s["trials"] for s in f.stages))
            self.assertEqual(f.expanded_nodes,sum(s["expanded_nodes"] for s in f.stages))
            self.assertLessEqual(f.expanded_nodes,16384)
            self.assertLessEqual(f.trials,256)

    def test_rank_deficiency_and_small_budget(self):
        x = [dict(a=i,b=2*i) for i in range(1,25)]
        y = [r['a']**2 for r in x]
        f = fit_structure(x,y,budget=24,joint=True)
        self.assertLessEqual(f.train_loss,1e-8)
        self.assertGreater(f.stages[0]['dependent'],0)
        for limit in (1,4,8,32):
            f = fit_structure(x,y,budget=limit,joint=True,nested=True,expanded_node_budget=limit)
            self.assertLessEqual(f.trials,limit)
            self.assertLessEqual(f.expanded_nodes,limit)

    def test_bad_options_and_leakage(self):
        x = data()
        for options in [dict(nested=True),dict(priors=(Expr.var('a'),)),
                        dict(joint=True,priors=(Expr.var('alien'),))]:
            with self.assertRaises(ValueError):
                fit_structure(x,[1]*72,budget=24,**options)
        with self.assertRaises(ValueError):
            fit_structure(x,[1]*72,budget=24,joint=True,validation_rows=x[:3],validation_targets=[1]*3)

    def test_learn_release_then_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            train = world(p/'train.jsonl','train',range(2,10),range(10,15))
            valid = world(p/'val.jsonl','val',[12,14],[21,23])
            query = world(p/'query.jsonl','q',[23],[7],labeled=False)
            for mode in ('joint','nested'):
                db = p/(mode+'.sqlite')
                opts = dict(store=db,train_path=train,validation_path=valid,source='test',
                            context='inventory',features=['x','y'],target='cost',budget=96,schedule=mode)
                result = learn(**opts)
                self.assertTrue(result['published'])
                self.assertTrue(learn(**opts)['replayed'])
                self.assertGreater(result['candidate_resources']['joint']['rank'],1)
                out = predict(store=db,release_id=result['release_id'],observations_path=query)
                self.assertAlmostEqual(out['predictions']['q-0'],161)


def episodes(seed, *, disrupt=False, unit='items'):
    rng = random.Random(seed)
    rows = []
    for i in range(24):
        a,b,z = (rng.uniform(-2,2) for _ in range(3))
        for j,(x,y) in enumerate(((a,b),(z+a*b+int(disrupt),z))):
            key = f'{seed}-{i}'
            rows.append(Observation(f'{key}/{j}',key,'inventory','line',j,
                                    {'a':Value('number',x,'items'),'b':Value('number',y,unit)}))
    return World('inventory',rows)


class DiscoveryTests(unittest.TestCase):
    def test_contrast_with_shared_unknown_shock(self):
        a,b,c = map(episodes,range(3))
        out = discover_relations(a,b,c,budget=48)
        self.assertEqual(out['evaluated'],3)
        self.assertEqual(out['confirmed'],1)
        self.assertTrue(out['relations'][-1]['confirmed'])
        veto = discover_relations(a,episodes(1,disrupt=True),c,budget=48)
        self.assertEqual(veto['confirmed'],0)
        self.assertEqual(out['relations'][-1]['candidate_id'],veto['relations'][-1]['candidate_id'])
        with self.assertRaises(ValueError):
            discover_relations(a,b,b,budget=48)

    def test_unrelated_units(self):
        result = discover_relations(*(episodes(i,unit='kg') for i in range(3)),budget=16)
        self.assertEqual(result['evaluated'],2)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [sys.executable,'-E','-S','-B','-m','ywm_research','discover-relations']
            for i,k in enumerate(('train','validation','final')):
                path = Path(tmp)/(k+'.jsonl')
                path.write_text(episodes(i).to_jsonl())
                cmd += ['--'+k,str(path)]
            self.assertEqual(json.loads(subprocess.check_output(cmd))['confirmed'],1)

    def test_value_arm_does_not_borrow_labels(self):
        pool = make_public_pool('inventory',seed=84,pool_size=24)
        f = run_discovery('inventory',pool.fields,pool.offers,pool.measure,
                          seed=84,budget=40,fit_budget=16,arm=EXPERIMENTAL_ARM)
        self.assertEqual(f.spent,40)
        self.assertFalse(f.resources['budget_violations'])
        self.assertTrue(any(d['task_priority'] is not None for d in f.decisions))
        evaluation = evaluate_discovery(f,_evaluation_provider('inventory',84,'validation',8),
                          _evaluation_provider('inventory',84,'final',24),expected_digest=f.digest,
                          expected_fields=pool.fields,expected_offers=pool.offers)
        self.assertEqual(evaluation['eligible_contracts'],len(f.tasks))

    def test_frozen_library_ablation_and_no_replay(self):
        def tasks(g):
            rng = random.Random(g)
            for k in range(2):
                pairs = []
                for _ in range(48):
                    a,b = rng.uniform(-2,2),rng.uniform(-2,2)
                    y = abs(a-b)*(a if g else 1)*(b if g==2 else 1)+(a*b if k else b)
                    pairs.append((dict(a=a,b=b),y))
                yield f'gen{g}/{k}', f'family{k}', pairs[:36],pairs[36:]
        for mode in ('frozen','learned'):
            study = TransferStudy(('a','b'),mode=mode)
            study.generation(tasks(0),budget=64)
            roots = {m.capability.id for m in study.modules}
            self.assertTrue(roots)
            with self.assertRaises(ValueError):
                study.generation(tasks(0))
            study.generation(tasks(1),budget=64)
            last = study.generation(tasks(2),budget=64)
            for r in last:
                self.assertEqual(r['verified'],mode=='learned')
                if mode=='learned':
                    self.assertTrue(set(r['matched_parents'])-roots)
                    self.assertTrue(study.scores)


class DelayedDiscoveryTests(unittest.TestCase):
    def test_structural_ambiguity_and_paid_measurement(self):
        from ywm_research.birth import fit
        rows = [dict(x=v) for v in (-2.1, -.6, 1.3, 1.8, 2.5)]
        labels = [abs(math.sin(r["x"])) for r in rows]
        tied = fit(rows, labels, budget=64, schedule="contrast")
        self.assertTrue(tied.alternatives)
        self.assertLessEqual(tied.trials, 64)
        for sign in (-1, 1):
            measured = fit(rows+[dict(x=4.)], labels+[sign*abs(math.sin(4.))],
                           budget=64, schedule="contrast")
            self.assertFalse(measured.alternatives)
            self.assertAlmostEqual(measured.capability.evaluate((4.5,)), sign*abs(math.sin(4.5)))

    def test_unresolved_contract_cannot_be_nominated(self):
        from ywm_research.active_discovery import (
            CONTRAST_ARM, ObservableField, ObservationOffer, _validate_frozen
        )
        xs = [random.Random(i).uniform(-2, 2) for i in range(48)]
        offers = [ObservationOffer(str(i), str(i), 0, 1, "y", (("x", 0, v),))
                  for i, v in enumerate(xs)]
        fields = [ObservableField("x", visible=True), ObservableField("y", horizons=(1,))]
        f = run_discovery("numeric", fields, offers, lambda i: abs(math.sin(xs[int(i)])),
                          arm=CONTRAST_ARM, budget=16)
        _validate_frozen(f)
        self.assertEqual(f.spent, 16)
        self.assertEqual(f.resources["ambiguous_contracts"], 1)
        self.assertIsNone(f.tasks[0].capability)
        self.assertFalse(f.nominations)

    def test_unknown_lag_and_late_veto(self):
        def events(seed, drift=False):
            rng = random.Random(seed)
            rows = []
            for i in range(20):
                name = f"{seed}-{i}"
                x = rng.uniform(-1, 1)
                for t in range(3):
                    value = x if not t else rng.uniform(-1, 1)
                    y = x*x+int(drift) if t==2 else rng.uniform(-1, 1)
                    rows.append(Observation(f"{name}-{t}",name,"numeric","agent",t,
                                {"u":Value("number",value),"v":Value("number",y)}))
            return World("numeric",rows)
        a,b,c=map(events,(1,2,3))
        r=discover_relations(a,b,c,max_horizon=2)
        found,=[entry for entry in r["relations"] if entry["confirmed"]]
        self.assertEqual((found["horizon"],found["fields"]),(2,["v"]))
        veto=discover_relations(a,b,events(3,True),max_horizon=2)
        self.assertEqual(veto["confirmed"],0)
        self.assertEqual([v["candidate_id"] for v in r["relations"]],
                         [v["candidate_id"] for v in veto["relations"]])
        with self.assertRaises(ValueError):
            discover_relations(a,b,b,max_horizon=2)

    def test_generator_updates_after_batch_only(self):
        from ywm_research.generation_policy import Policy
        policy=Policy()
        policy.attempts["sin"]=50
        policy.hits["cos"]=2
        policy.attempts["cos"]=2
        self.assertEqual(policy.edit_order("learn","a")[0],"cos")
        self.assertEqual(policy.edit_order("fixed","a")[0],"sin")
        study=TransferStudy(("u","v"),mode="recursive",edits="learn")
        rng=random.Random(42)
        samples=[({"u":x,"v":y},math.sin(x*x+y**3))
                 for x,y in [(rng.random(),rng.random()) for _ in range(44)]]
        batch=("id","family",samples[:32],samples[32:])
        with self.assertRaises(ValueError):
            study.generation([batch,batch],budget=65)
        self.assertFalse(study.policy.attempts)
        r,=study.generation([batch],budget=65)
        self.assertTrue(study.policy.attempts)
        self.assertLessEqual(r["screening"]["generated"],192)
        self.assertLessEqual(r["trials"],65)

    def test_response_lag_controls_and_invalid_windows(self):
        from ywm_research.interventions import discover_interventions

        def paired(seed, reverse=False):
            rng=random.Random(seed)
            rows=[]
            for i in range(25):
                key=f"{seed}/{i}"
                x=rng.uniform(-1,1)
                z=rng.uniform(-1,1)
                for arm in ("control","treatment"):
                    value=x+int(arm=="treatment")*rng.uniform(.1,1)
                    for t in range(3):
                        u=value if not t else rng.random()
                        v=(value*z*(-1 if reverse else 1)) if t==2 else z
                        attrs={"a":Value("number",u),"b":Value("number",v)}
                        rows.append(Observation(f"{key}/{arm}/{t}",key,"numeric",arm,t,attrs))
            return World("numeric",rows)
        a,b,c=map(paired,range(3))
        result=discover_interventions(a,b,c,max_horizon=2)
        item,=[r for r in result["responses"] if r["confirmed"]]
        self.assertEqual((item["left"],item["horizon"]),("b",2))
        self.assertEqual(discover_interventions(a,b,paired(2,True),max_horizon=2)["confirmed"],0)
        with self.assertRaises(ValueError):
            discover_interventions(a,b,World(c.domain,c.observations[1:]),max_horizon=2)
        with self.assertRaises(ValueError):
            discover_interventions(a,b,c,max_horizon=9)
