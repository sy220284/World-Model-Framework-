"""Offline research tests. No experiment generators or optional dependencies."""
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from ywm_research.bounded_structure import fit_structure
from ywm_research.interventions import discover_interventions
from ywm_research.joint_transfer import TransferStudy
from ywm_research.structure import Expr
from ywm_research.world import Observation, Value, World


def fit_example(seed,fn, *, corrupt=False, budget=256):
    rng = random.Random(seed)
    rows = [dict(zip('abcd',[rng.uniform(-1.5,1.5) for _ in range(4)])) for _ in range(80)]
    targets = [fn(**r) for r in rows]
    return fit_structure(rows[:48],targets[:48],validation_rows=rows[48:],
                         validation_targets=[t+int(corrupt) for t in targets[48:]],
                         budget=budget,joint=True,nested=True,deep=True)


class DeepSearchTests(unittest.TestCase):
    def test_amplitude_and_argument_recovery(self):
        for fn in [lambda a,b,c,d:math.tanh((a*b+.33*c)/(1+d*d))+d,
                   lambda a,b,c,d:math.sin(.9*a*c+.3*d)/(1+abs(b))+.2*a]:
            fit = fit_example(111,fn)
            self.assertEqual(fit.status,'admitted')
            self.assertGreater(fit.stages[1]['gain_probes'],0)
            self.assertAlmostEqual(fit.capability.expr.evaluate(dict(a=3,b=-2,c=1.8,d=2.1)),
                                   fn(3,-2,1.8,2.1),7)
            self.assertEqual(sum(s['trials'] for s in fit.stages),fit.trials)
            self.assertEqual(sum(s['expanded_nodes'] for s in fit.stages),fit.expanded_nodes)
            self.assertLessEqual(fit.trials,256)
            self.assertLessEqual(fit.expanded_nodes,16384)

    def test_wrong_validation_cannot_select_a_second_winner(self):
        def fn(a,b,c,d):
            return math.cos(.8*a*b-.46*c*d)+.3*d
        a = fit_example(17,fn)
        b = fit_example(17,fn,corrupt=True)
        self.assertEqual((a.status,b.status),('admitted','rejected'))
        self.assertEqual(a.capability.id,b.capability.id)

    def test_no_false_admission_on_unresolved_fit(self):
        fit = fit_example(17,lambda a,b,c,d:math.tanh((a*b+.33*c)/(1+d*d))+d)
        if fit.status=='admitted':
            self.assertLessEqual(fit.validation_loss,1e-8)
        else:
            self.assertGreater(max(fit.train_loss,fit.validation_loss),1e-8)

    def test_constraints(self):
        fit = fit_example(17,lambda a,b,c,d:math.sin(a*b+c)/(1+d*d),budget=42)
        self.assertNotIn('deep',[r['stage'] for r in fit.stages])
        self.assertLessEqual(fit.trials,42)
        with self.assertRaises(ValueError):
            fit_structure([{'x':1}],[1],budget=24,deep=True)


def tasks(g,letters):
    rng = random.Random(g)
    for k in range(3):
        cases = []
        for _ in range(48):
            a,b = rng.uniform(-2,2),rng.uniform(-2,2)
            f = abs(a-b)*(a if g else 1)
            cases.append((dict(zip(letters,(a,b))),f+(a*b,a,b*b)[k]))
        yield f'{g}/{k}',f'family{k}',cases[:36],cases[36:]


class DomainTests(unittest.TestCase):
    def test_projection_protects_native_terms(self):
        rng = random.Random(923)
        x = [dict(zip('abc',[rng.uniform(-2,2) for k in range(3)])) for _ in range(48)]
        y = [math.sin(r['a']*r['b'])+.78*r['c'] for r in x]
        priors = tuple(Expr.call('sin',Expr.call('add',Expr.var('c'),Expr.const(i)))
                       for i in range(36))
        a = fit_structure(x,y,budget=64,joint=True)
        b = fit_structure(x,y,budget=64,joint=True,protect=True,priors=priors)
        self.assertLessEqual(a.train_loss,1e-8)
        self.assertEqual(a.capability.id,b.capability.id)
        self.assertFalse(b.stages[0]['prior_digests'])
        with self.assertRaises(ValueError):
            fit_structure(x,y,budget=64,joint=True,protect=True,priors=priors*2)

    def test_rebinding_provenance_and_rollback(self):
        study = TransferStudy(('x','y'),mode='protected')
        schema = dict.fromkeys('ab','1')
        study.domain('inventory',schema,tasks(0,'ab'),budget=64)
        self.assertTrue(study.modules)
        with self.assertRaises(ValueError):
            study.domain('inventory',schema,tasks(1,'ab'))
        with self.assertRaises(ValueError):
            study.domain('knowledge',{'u':'kg','v':'1'},tasks(1,'uv'))
        with self.assertRaises(ValueError):
            study.domain('knowledge',schema,tasks(1,'uv'))
        self.assertEqual(study.domains,{'inventory'})
        self.assertEqual(study.names,('x','y'))
        results = study.domain('knowledge',dict.fromkeys('uv','1'),tasks(1,'uv'),budget=64)
        for r in results:
            self.assertTrue(r['verified'])
            self.assertEqual(r['parent_domains'],['inventory'])
            self.assertEqual(r['capability'].params,('u','v'))
            self.assertLessEqual(r['screening']['extra_columns'],36)


def episodes(seed, *, offset=0., changed_twice=False, unit='units', reverse=False):
    rng = random.Random(seed)
    rows = []
    for i in range(32):
        key = f'{seed}/{i}'
        x,k = rng.uniform(-2,2),rng.uniform(-2,2)
        for arm in ('control','treatment'):
            delta = rng.uniform(.2,1.2) if arm=='treatment' else 0.
            u = x+delta
            noise = rng.gauss(0,1)
            before = (u,k+int(changed_twice)*delta,k*k,x*x)
            after = (rng.random(),rng.random(),u*k+(1.67+offset)*noise,noise)
            name = ('control' if arm=='treatment' else 'treatment') if reverse else arm
            for time,values in enumerate((before,after)):
                attrs = {f:Value('number',v,unit if f=='d' else 'units') for f,v in zip('abcd',values)}
                rows.append(Observation(f'{key}/{name}/{time}',key,'knowledge',name,time,attrs))
    return World('knowledge',rows)


class InterventionTests(unittest.TestCase):
    def test_unknown_contrast_and_no_outcome_leak(self):
        worlds = tuple(map(episodes,(4,5,6)))
        result = discover_interventions(*worlds)
        self.assertEqual(result['confirmed'],1)
        r, = [r for r in result['responses'] if r['confirmed']]
        self.assertEqual((r['changed'],r['left'],r['right']),('a','c','d'))
        self.assertAlmostEqual(r['ratio'],1.67)
        expr = Expr.from_json(r['expression'])
        self.assertAlmostEqual(expr.evaluate(dict(a=2,b=3)),6)
        self.assertEqual(discover_interventions(*worlds,contrasts=False)['confirmed'],0)

    def test_reversed_replay_and_invalid_design(self):
        a,b,c = map(episodes,(4,5,6))
        for bad in (episodes(6,changed_twice=True),episodes(6,unit='kg'),episodes(4,reverse=True),
                    World(c.domain,c.observations[:-1])):
            with self.assertRaises(ValueError):
                discover_interventions(a,b,bad)

    def test_holdout_veto(self):
        a,b = map(episodes,(4,5))
        original = discover_interventions(a,b,episodes(6))
        changed = discover_interventions(a,b,episodes(6,offset=.3))
        self.assertEqual(changed['confirmed'],0)
        self.assertEqual([r.get('expression') for r in original['responses']],
                         [r.get('expression') for r in changed['responses']])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [sys.executable,'-E','-S','-B','-m','ywm_research','discover-interventions']
            for i,k in enumerate(('train','validation','final')):
                path = Path(tmp)/(k+'.jsonl')
                path.write_text(episodes(i).to_jsonl())
                cmd.extend(['--'+k,str(path)])
            self.assertEqual(json.loads(subprocess.check_output(cmd))['confirmed'],1)
