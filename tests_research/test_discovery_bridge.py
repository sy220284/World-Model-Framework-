"""Real paid discovery -> same verified standalone stage program (public data)."""
import tempfile
import sqlite3
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from ywm_research.active_discovery import (
    EvaluationCase, ObservableField, ObservationOffer, run_discovery,
)
from ywm_research.backends import NumericContract
from ywm_research.discovery_bridge import publish_confirmed_discovery
from ywm_research.memory import Memory
from ywm_research.stage_runtime import StageStep, run_stages
from ywm_research.stage_tasks import InputBinding, TaskContract, learn_stage_task
from ywm_research.structure import Capability, Expr
from ywm_research.world import Observation, Value, World


class DiscoveryBridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"ledger.db"
        self.source="public-invented-bridge"

    def fixture(self, domain="inventory",*,budget=20,missing_every=None):
        first,second,target=("opening","received","closing") if domain=="inventory" else (
            ("docs","incoming","total") if domain=="knowledge" else ("tiles","bonus","score"))
        unit="count"
        fields=(ObservableField(first,unit,visible=True),ObservableField(second,unit,visible=True),
                ObservableField(target,unit,horizons=(0,)))
        truth={}
        offers=[]
        for i in range(30):
            row={first:3+2*i,second:1+(i*i%17)}
            offer=ObservationOffer(f"offer:{i}",f"learn-ep:{i}",0,0,target,
                tuple((name,0,value) for name,value in row.items()),entity=f"item:{i}")
            offers.append(offer)
            truth[offer.id]=sum(row.values())
        calls=[]
        def oracle(identity):
            calls.append(identity)
            if missing_every is not None and int(identity.split(":")[-1])%missing_every==0:
                return None
            return truth[identity]
        frozen=run_discovery(domain,fields,tuple(offers),oracle,budget=budget,fit_budget=64,seed=17)
        self.assertEqual(frozen.spent,len(calls))
        self.assertTrue(frozen.nominations,frozen.to_record())
        task=frozen.tasks[0]
        self.assertIn(task.contract.id,frozen.nominations)
        step=StageStep("数",domain+".declared-total",NumericContract(domain,task.contract.feature_units,target,unit),
             TaskContract(domain+".measured-total",tuple(InputBinding(name,"observed") for name in task.contract.features),0))
        def cases(tag,start,count,bias=0):
            return tuple(EvaluationCase(f"{tag}:{i}",f"{tag}-ep:{i}",
                tuple((name,start+i*3 if name==first else 4+(i*i%13)) for name in task.contract.features),
                start+i*3+4+(i*i%13)+bias,anchor_time=0,target_time=0,
                feature_units=task.contract.feature_units,entity=f"item:{i}")
                         for i in range(count))
        def worlds(tag,start,count,bias=0):
            cases_=cases(tag,start,count,bias)
            q,o=[],[]
            for c in cases_:
                q.append(Observation(c.id,c.episode,domain,c.entity,0,
                             {name:Value("number",value,unit) for name,value in c.features}))
                o.append(Observation(c.id+":out",c.episode,domain,c.entity,0,
                             {target:Value("number",c.target_value,unit)}))
            return World(domain,tuple(q)),World(domain,tuple(o))
        v={task.contract.id:cases("active-val",100,8)}
        f={task.contract.id:cases("active-final",200,12)}
        q,o=worlds("fresh-val",300,8)
        kwargs={"frozen":frozen,"expected_digest":frozen.digest,"expected_offers":tuple(offers),
                "expected_fields":fields,"contract_id":task.contract.id,"expected_candidate_id":task.capability.id,
                "step":step,"source":self.source,"discovery_validation":v,"discovery_final":f,
                "admission_query":q,"admission_outcomes":o,"max_mse":1e-8,"max_abs_error":1e-5,"publish":True}
        return kwargs, task, worlds, cases, len(calls)

    def test_paid_candidate_publishes_same_expression_and_runs_all_three_domains(self):
        for domain in ("inventory","knowledge","puzzle"):
            kw,task,worlds,_,paid=self.fixture(domain)
            path=self.path.with_name(domain+".db")
            with Memory(path) as m:
                # The bridge must never fit a replacement after discovery.
                with patch("ywm_research.birth.fit",side_effect=AssertionError("must not retrain candidate")):
                    r=publish_confirmed_discovery(m,**kw)
                self.assertTrue(r["published"],r)
                self.assertEqual(r["candidate_id"],task.capability.id)
                self.assertEqual(Capability.from_json(m.get(r["release_id"])["program"]).id,task.capability.id)
                self.assertEqual(r["paid_learning_receipts"],paid)
                self.assertEqual(r["training_labels"],task.known)
                self.assertEqual(r["unqueried_public_offers"],30-paid)
                query,actual=worlds("independent-run",400,3)
                result=run_stages(m,(kw["step"],),query)
                for run,out in zip(result["executions"],actual.observations,strict=True):
                    self.assertAlmostEqual(run["output"]["value"],out.attributes[task.contract.target].value)
                self.assertEqual(m.status()["splits"],{"train":30,"validation":16,"blind":12})
                self.assertEqual(m.status()["validation_claims"],8)
                events=m.events()
                event=next(e for e in events if e["kind"]=="stage_task_publish")
                proof=event["result"]["request"]["proof"]["discovery"]
                self.assertEqual(proof["frozen_digest"],kw["frozen"].digest)
                self.assertEqual(proof["candidate_id"],task.capability.id)
                self.assertEqual(proof["original_confirmation"]["admission"],"admitted")
                self.assertTrue(proof["original_confirmation"]["effective_discovery"])
                prior=event["result"]["request"]["prior_exposures"]
                self.assertEqual(len(prior["train"]),30-task.known)
                self.assertEqual(len(prior["validation"]),8)
                self.assertEqual(len(prior["blind"]),12)
                self.assertTrue(all(set(row)=={"source","sample_id","episode","payload_hash"}
                                    for rows in prior.values() for row in rows))
                before=m.status()
                second=publish_confirmed_discovery(m,**kw)
                self.assertEqual(second["release_id"],r["release_id"])
                self.assertEqual(m.status(),before)
                if domain=="inventory":
                    t=worlds("successor-train",600,8,bias=1)
                    v=worlds("successor-val",700,8,bias=1)
                    successor=learn_stage_task(m,kw["step"],*t,*v,source=self.source)
                    self.assertTrue(successor["published"])
                    self.assertNotEqual(successor["release_id"],r["release_id"])
                    self.assertEqual(m.get(r["release_id"])["status"],"retired")
                    q,o=worlds("successor-check",800,3,bias=1)
                    for run,out in zip(run_stages(m,(kw["step"],),q)["executions"],o.observations,strict=True):
                        self.assertAlmostEqual(run["output"]["value"],out.attributes[task.contract.target].value)

    def test_default_and_digest_or_candidate_substitution_are_rejected(self):
        kw,task,_,_,_=self.fixture()
        with Memory(self.path) as m:
            before=m.status()
            with self.assertRaises(ValueError):
                publish_confirmed_discovery(m,**{k:v for k,v in kw.items() if k!="publish"})
            for edit in ({"expected_digest":"a"*64},{"expected_candidate_id":"b"*64},
                         {"max_mse":1e-5},{"discovery_validation":{"frozen_digest":kw["frozen"].digest}}):
                with self.assertRaises(ValueError):
                    publish_confirmed_discovery(m,**{**kw,**edit})
            fake=Capability(task.capability.params,Expr.var(task.capability.params[0]))
            changed=replace(kw["frozen"],tasks=(replace(task,capability=fake),))
            with self.assertRaises(ValueError):
                publish_confirmed_discovery(m,**{**kw,"frozen":changed})
            self.assertEqual(m.status(),before)

    def test_unconfirmed_and_weak_stage_validation_never_publish_active(self):
        for bad in ("original","stage"):
            kw,task,worlds,cases,_=self.fixture()
            path=self.path.with_name(bad+".db")
            if bad=="original":
                kw["discovery_final"]={task.contract.id:cases("active-final",200,12,bias=10000)}
            else:
                kw["admission_query"],kw["admission_outcomes"]=worlds("fresh-val",300,8,bias=.01)
            with Memory(path) as m:
                r=publish_confirmed_discovery(m,**kw)
                self.assertFalse(r["published"])
                self.assertEqual(r["status"],"quarantined")
                self.assertEqual(m.active(),[])
                self.assertEqual(m.status()["splits"],{"train":30,"validation":16,"blind":12})
                self.assertEqual(m.status()["validation_claims"],8)
                if bad=="original":
                    self.assertFalse(r["confirmed_discovery"])
                else:
                    self.assertTrue(r["confirmed_discovery"])
                    self.assertGreater(r["validation_mse"],1e-8)

    def test_prior_identity_and_evaluation_roles_cannot_be_used_as_fresh_evidence(self):
        kw,task,worlds,_,_=self.fixture()
        with Memory(self.path) as m:
            before=m.status()
            # Same episode with different raw IDs, and same input even after
            # renaming episodes, are both forbidden as fresh stage validation.
            for mixed in (worlds("active-final",450,8),worlds("renamed-active-val",100,8)):
                with self.assertRaises(ValueError):
                    publish_confirmed_discovery(m,**{**kw,"admission_query":mixed[0],"admission_outcomes":mixed[1]})
                self.assertEqual(m.status(),before)
            r=publish_confirmed_discovery(m,**kw)
            self.assertTrue(r["published"])
            before=m.status()
            blind=kw["discovery_final"][task.contract.id][0]
            with self.assertRaises(ValueError):
                m.record_samples([{"source":self.source,"episode":blind.episode,"sample_id":"renamed",
                                   "payload":{"x":1}}],"train","blind-as-training")
            consumed=kw["discovery_validation"][task.contract.id][0]
            generic=Capability(("x",),Expr.var("x"))
            with self.assertRaises(ValueError):
                m.publish("other","numeric-signature",generic.to_json(),evidence={
                    "passed":True,"validation":[{"source":self.source,"episode":consumed.episode,
                                                 "sample_id":consumed.id}]},receipt="old-active-admission")
            other=StageStep("用","inventory.other",kw["step"].contract,kw["step"].task_contract)
            t=worlds("new-training",700,8)
            v=worlds("active-val",800,8)
            with self.assertRaises(ValueError):
                learn_stage_task(m,other,*t,*v,source=self.source)
            self.assertEqual(before,m.status())

    def test_bridge_never_replaces_an_existing_active_route(self):
        kw,_,worlds,_,_=self.fixture()
        with Memory(self.path) as m:
            t=worlds("existing-t",600,8,bias=1);v=worlds("existing-v",700,8,bias=1)
            published=learn_stage_task(m,kw["step"],*t,*v,source=self.source)
            self.assertTrue(published["published"])
            before=m.status()
            with self.assertRaises(ValueError):
                publish_confirmed_discovery(m,**kw)
            self.assertEqual(before,m.status())
            self.assertEqual(m.active(kw["step"].context)[0]["id"],published["release_id"])

    def test_prior_role_conflict_aborts_whole_task_intake(self):
        kw,task,_,_,_=self.fixture()
        with Memory(self.path) as m:
            first=kw["expected_offers"][0]
            m.record_samples([{"source":self.source,"episode":first.episode,"sample_id":"sealed",
                               "payload":{"x":1}}],"blind","sealed-episode")
            before=m.status()
            with self.assertRaises(ValueError):
                publish_confirmed_discovery(m,**kw)
            self.assertEqual(before,m.status())

    def test_selected_confirmation_cannot_use_lagged_inputs(self):
        kw,task,_,_,_=self.fixture()
        batch=kw["discovery_final"][task.contract.id]
        lagged=tuple(replace(c,anchor_time=1,target_time=1,
                             feature_times=tuple((name,0) for name,_ in c.features)) for c in batch)
        with Memory(self.path) as m:
            before=m.status()
            with self.assertRaises(ValueError):
                publish_confirmed_discovery(m,**{**kw,"discovery_final":{task.contract.id:lagged}})
            self.assertEqual(before,m.status())

    def test_corrupt_original_role_evidence_blocks_execution(self):
        kw,task,worlds,_,_=self.fixture()
        with Memory(self.path) as m:
            result=publish_confirmed_discovery(m,**kw)
            self.assertTrue(result["published"])
        old=kw["discovery_final"][task.contract.id][0]
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE samples SET payload_hash=? WHERE source=? AND sample_id=?",
                       ("a"*64,self.source,old.id))
        query,_=worlds("integrity-check",450,4)
        with Memory(self.path) as m:
            before=m.status()
            with self.assertRaises(ValueError):
                run_stages(m,(kw["step"],),query)
            self.assertEqual(before,m.status())

    def test_all_paid_frozen_session_cannot_be_aliased_to_another_task(self):
        kw,task,worlds,cases,paid=self.fixture(budget=30)
        self.assertEqual(paid,30)
        self.assertEqual(task.known,30)
        with Memory(self.path) as m:
            first=publish_confirmed_discovery(m,**kw)
            self.assertTrue(first["published"])
            before=m.status()
            alternate=StageStep("用","inventory.alias",kw["step"].contract,
                    TaskContract("different-declared-meaning",kw["step"].task_contract.inputs,0))
            q,o=worlds("fresh-alternate-val",600,8)
            changed={**kw,"step":alternate,"admission_query":q,"admission_outcomes":o,
                     "discovery_validation":{task.contract.id:cases("alternate-active-val",800,8)},
                     "discovery_final":{task.contract.id:cases("alternate-active-final",900,12)}}
            with self.assertRaises(ValueError):
                publish_confirmed_discovery(m,**changed)
            self.assertEqual(before,m.status())

    def test_paid_unknown_and_unqueried_offers_stay_exposures_not_labels(self):
        kw,task,_,_,paid=self.fixture(missing_every=5)
        self.assertLess(task.known,paid)
        with Memory(self.path) as m:
            result=publish_confirmed_discovery(m,**kw)
            self.assertTrue(result["published"])
            self.assertEqual(result["training_labels"],task.known)
            self.assertEqual(result["paid_learning_receipts"],paid)
            self.assertEqual(result["unqueried_public_offers"],30-paid)
            self.assertEqual(m.status()["splits"]["train"],30)
            event=next(e["result"]["request"] for e in m.events() if e["kind"]=="stage_task_publish")
            self.assertEqual(len(event["train"]),task.known)
            self.assertEqual(len(event["prior_exposures"]["train"]),30-task.known)

    def test_renamed_episode_cannot_reuse_evaluation_raw_identity_in_stage_learning(self):
        kw,task,worlds,_,_=self.fixture()
        with Memory(self.path) as m:
            accepted=publish_confirmed_discovery(m,**kw)
            self.assertTrue(accepted["published"])
            before=m.status()
            other=StageStep("用","inventory.genuine-other-task",kw["step"].contract,
                            kw["step"].task_contract)
            independent_val=worlds("independent-other-val",700,8)
            old_cases=kw["discovery_final"][task.contract.id][:8]
            # Preserve original hidden evaluation identity on either side of
            # a new logical task label; merely rename episode and other ID.
            for reuse_query_id in (True,False):
                queries,outcomes=[],[]
                for c in old_cases:
                    episode="renamed:"+c.episode
                    qid=c.id if reuse_query_id else "different-query:"+c.id
                    oid="different-outcome:"+c.id if reuse_query_id else c.id
                    queries.append(Observation(qid,episode,task.contract.domain,c.entity,c.anchor_time,
                        {name:Value("number",value,dict(task.contract.feature_units)[name])
                         for name,value in c.features}))
                    outcomes.append(Observation(oid,episode,task.contract.domain,c.entity,c.target_time,
                        {task.contract.target:Value("number",c.target_value,task.contract.unit)}))
                apparent_train=(World(task.contract.domain,tuple(queries)),
                                World(task.contract.domain,tuple(outcomes)))
                with self.assertRaises(ValueError):
                    learn_stage_task(m,other,*apparent_train,*independent_val,source=self.source)
                self.assertEqual(before,m.status())
            # Genuinely new source events and labels for a different task
            # are allowed, and their exact legitimate retry remains free.
            independent_train=worlds("actual-new-other-t",600,8)
            a=learn_stage_task(m,other,*independent_train,*independent_val,source=self.source)
            self.assertTrue(a["published"])
            before=m.status()
            b=learn_stage_task(m,other,*independent_train,*independent_val,source=self.source)
            self.assertEqual(a,b)
            self.assertEqual(before,m.status())

    def test_reverse_bridge_cannot_reuse_an_earlier_ordinary_stage_validation(self):
        kw,_,worlds,_,_=self.fixture()
        for rename in (False,True):
            path=self.path.with_name("reverse-"+str(rename)+".db")
            with Memory(path) as m:
                other=StageStep("用","inventory.prior-ordinary",kw["step"].contract,
                                kw["step"].task_contract)
                t=worlds("prior-learn",700,8)
                v=worlds("active-val",100,8)
                if rename:
                    v=tuple(World(w.domain,tuple(replace(o,episode="other:"+o.episode)
                                                  for o in w.observations)) for w in v)
                previous=learn_stage_task(m,other,*t,*v,source=self.source)
                self.assertTrue(previous["published"])
                before=m.status()
                with self.assertRaises(ValueError):
                    publish_confirmed_discovery(m,**kw)
                self.assertEqual(before,m.status())

    def test_inconsistent_fresh_raw_fact_outcome_cannot_be_admitted(self):
        kw,_,_,_,_=self.fixture()
        outcome=kw["admission_outcomes"].observations[0]
        query=kw["admission_query"].observations[0]
        conflicting=replace(outcome,attributes={**outcome.attributes,"opening":
                            Value("number",query.attributes["opening"].value+1,"count")})
        bad=World(outcome.domain,(conflicting,*kw["admission_outcomes"].observations[1:]))
        with Memory(self.path) as m:
            before=m.status()
            with self.assertRaises(ValueError):
                publish_confirmed_discovery(m,**{**kw,"admission_outcomes":bad})
            self.assertEqual(before,m.status())

    def test_shared_evaluator_facts_and_same_target_labels_must_agree(self):
        for same_target in (False,True):
            # Actual discoveries from two independently paid contract pools;
            # evaluator roles may legitimately share consistent facts.
            fields=(ObservableField("opening","count",visible=True),
                    ObservableField("received","count",visible=True),
                    ObservableField("closing","count",horizons=(0,1) if same_target else (0,)))
            if not same_target:
                fields+=(ObservableField("weighted_total","count",horizons=(0,)),)
            targets=(("closing",0),("closing",1)) if same_target else (("closing",0),("weighted_total",0))
            def law(target,a,b):
                return a+b if target=="closing" else 2*a+b
            offers=[];truth={}
            for j,(target,horizon) in enumerate(targets):
                for i in range(30):
                    a,b=3+2*i+j*100,1+i*i%17
                    o=ObservationOffer(f"multi:{j}:{i}",f"multi-ep:{j}:{i}",0,horizon,target,
                            (("opening",0,a),("received",0,b)),entity=f"item:{i}")
                    offers.append(o);truth[o.id]=law(target,a,b)
            frozen=run_discovery("inventory",fields,tuple(offers),truth.__getitem__,
                                  budget=48,seed=23,fit_budget=64,max_nominations=2)
            self.assertEqual(len(frozen.nominations),2)
            selected=next(t for t in frozen.tasks if t.contract.target=="closing" and t.contract.horizon==0)
            step=StageStep("数","inventory.multi",NumericContract("inventory",selected.contract.feature_units,
                          "closing","count"),TaskContract("stock",tuple(InputBinding(n,"observed")
                          for n in selected.contract.features),0))
            def evaluation(role,base,count,conflict):
                batches={}
                for j,t in enumerate(frozen.tasks):
                    cs=[]
                    anchor=1-t.contract.horizon if same_target else 0
                    for i in range(count):
                        a,b=base+3*i+(j*100 if conflict else 0),1+i%7
                        cs.append(EvaluationCase(f"{role}:{j}:{i}",f"{role}-shared:{i}",
                            (("opening",a),("received",b)),law(t.contract.target,a,b),
                            anchor_time=anchor,target_time=anchor+t.contract.horizon,
                            feature_units=t.contract.feature_units,entity=f"item:{i}"))
                    batches[t.contract.id]=tuple(cs)
                return batches
            qs=[];os=[]
            for i in range(8):
                a,b=3000+3*i,1+i%7
                qs.append(Observation(f"fresh:q:{i}",f"fresh-ep:{i}","inventory",f"item:{i}",0,
                              {"opening":Value("number",a,"count"),"received":Value("number",b,"count")}))
                os.append(Observation(f"fresh:o:{i}",f"fresh-ep:{i}","inventory",f"item:{i}",0,
                              {"closing":Value("number",a+b,"count")}))
            kw={"frozen":frozen,"expected_digest":frozen.digest,"expected_offers":tuple(offers),
                "expected_fields":fields,"contract_id":selected.contract.id,
                "expected_candidate_id":selected.capability.id,"step":step,"source":self.source,
                "discovery_validation":evaluation("validation",1000,8,True),
                "discovery_final":evaluation("final",2000,12,False),
                "admission_query":World("inventory",tuple(qs)),"admission_outcomes":World("inventory",tuple(os)),
                "max_mse":1e-8,"max_abs_error":1e-5,"publish":True}
            with Memory(self.path.with_name("shared-"+str(same_target)+".db")) as m:
                before=m.status()
                with self.assertRaises(ValueError):
                    publish_confirmed_discovery(m,**kw)
                self.assertEqual(before,m.status())
                kw["discovery_validation"]=evaluation("validation",1000,8,False)
                result=publish_confirmed_discovery(m,**kw)
                self.assertTrue(result["published"],result)
