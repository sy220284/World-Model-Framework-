"""Fresh reuse authorization must survive the transaction boundary."""
from pathlib import Path
import tempfile
import unittest

from ywm_research.memory import Memory, canonical_hash

SIG={'numeric_contract':{'domain':'inventory','features':[['stock','items']],
                         'target':'closing','target_unit':'items'}}


def evidence(memory,tag):
    row={'source':'invented-inventory','episode':tag,'sample_id':tag,'payload':{'units':3}}
    memory.record_samples([row],'validation','sample:'+tag)
    return {'passed':True,'validation':[{k:row[k] for k in ('source','episode','sample_id')}]}


def add(memory,tag,context='source',program=None,dependencies=(),**kwargs):
    model=program if program is not None else {'params':['stock'],'expr':{'var':'stock'}}
    return memory.publish(context,SIG,model,dependencies,evidence(memory,tag),'publish:'+tag,**kwargs)


class RequireActiveTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory();self.addCleanup(self.directory.cleanup)
        self.path=Path(self.directory.name)/'ledger.sqlite'
        self.first=Memory(self.path);self.addCleanup(self.first.close)

    def test_fresh_publication_rejects_retired_snapshot_without_consuming_validation(self):
        parent=add(self.first,'parent')
        self.assertEqual(self.first.get(parent['id'])['status'],'active')
        val=evidence(self.first,'new-child')
        with Memory(self.path) as writer:
            writer.retire(parent['id'],'retire-parent')
            before=self.first.status()
            with self.assertRaisesRegex(ValueError,'active'):
                self.first.publish('child',SIG,{'formula':'uses-parent'},(parent['id'],),val,
                                   'child-result',require_active=(parent['id'],))
            self.assertEqual(before,self.first.status())
            self.assertIsNone(self.first.receipt('child-result'))
            # The identical request and unspent validation can succeed once a
            # fresh authorization has actually been restored, not by replay.
            writer.activate(parent['id'],'reactivate-parent')
            result=self.first.publish('child',SIG,{'formula':'uses-parent'},(parent['id'],),val,
                                      'child-result',require_active=(parent['id'],))
            self.assertEqual(result['status'],'active')
            self.assertEqual(self.first.status()['validation_claims'],2)
            writer.retire(parent['id'],'retire-again')
            # An exact receipt retry is historical, not permission to publish anew.
            self.assertEqual(result,self.first.publish('child',SIG,{'formula':'uses-parent'},(parent['id'],),val,
                                                     'child-result',require_active=(parent['id'],)))
            self.assertEqual(self.first.get(parent['id'])['status'],'retired')

    def test_replacement_and_quarantine_do_not_authorize_new_use(self):
        parent=add(self.first,'parent')
        val=evidence(self.first,'fresh-validation')
        with Memory(self.path) as writer:
            replacement=add(writer,'replacement',program={'params':['stock'],'expr':{'const':0}})
            self.assertEqual(self.first.get(parent['id'])['status'],'retired')
            before=self.first.status()
            with self.assertRaisesRegex(ValueError,'active'):
                self.first.publish('child',SIG,{'x':1},(parent['id'],),val,'stale',require_active=(parent['id'],))
            self.assertEqual(before,self.first.status())
            writer.quarantine(replacement['id'],'quarantine')
            before=self.first.status()
            with self.assertRaisesRegex(ValueError,'active'):
                self.first.publish('child',SIG,{'x':1},(),val,'disabled',require_active=(replacement['id'],))
            self.assertEqual(before,self.first.status())
        with self.assertRaises(ValueError):
            self.first.publish('child',SIG,{'x':1},(),val,'missing',require_active=('unknown-release',))
        self.assertIsNone(self.first.receipt('missing'))
        # Historic validated dependencies still work via the old publication
        # contract, where the caller did not assert newly selected active roots.
        old=self.first.publish('child',SIG,{'x':1},(parent['id'],),val,'legacy-child')
        self.assertEqual(old['status'],'active')

    def test_same_context_direct_forwarding_can_require_existing_release(self):
        first=add(self.first,'base')
        fresh=evidence(self.first,'revalidation')
        result=self.first.publish(first['context'],first['signature'],first['program'],
                                  first['dependencies'],fresh,'revalidate',require_active=(first['id'],))
        self.assertTrue(result['revalidated'])
        self.assertEqual(first['id'],result['id'])
        self.assertEqual(result['status'],'active')
        self.assertEqual(self.first.status()['capabilities'],1)

    def test_request_hash_legacy_compatibility_and_nonempty_set_identity(self):
        program={'formula':'legacy'}
        val=evidence(self.first,'legacy')
        result=self.first.publish('legacy',SIG,program,evidence=val,receipt='legacy')
        event=self.first.events()[-1]
        old_hash=canonical_hash({'kind':'publish','request':{
            'content':{'context':'legacy','signature':SIG,'program':program,'dependencies':[]},'evidence':val}})
        self.assertEqual(event['request_hash'],old_hash)
        self.assertEqual(result,self.first.publish('legacy',SIG,program,evidence=val,receipt='legacy',require_active=()))
        a=add(self.first,'a',context='a'); b=add(self.first,'b',context='b')
        val=evidence(self.first,'required')
        one=self.first.publish('new',SIG,{'formula':'new'},evidence=val,receipt='new',require_active=(a['id'],b['id']))
        two=self.first.publish('new',SIG,{'formula':'new'},evidence=val,receipt='new',require_active=(b['id'],a['id']))
        self.assertEqual(one,two)
        with self.assertRaisesRegex(ValueError,'different request'):
            self.first.publish('new',SIG,{'formula':'new'},evidence=val,receipt='new',require_active=(a['id'],))


if __name__=='__main__':unittest.main()
