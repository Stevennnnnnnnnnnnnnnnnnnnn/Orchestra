import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
from itertools import product

from orchestra_core.resources import Limits,placement,GIB
from orchestra_core.inference import Model,ModelHistory,Router,rank,ModelFailure,OllamaRuntime
from orchestra_core.store import Store
from orchestra_core.controller import Controller,Registry,Task
from orchestra_core.evolve import SortNetwork,Polynomial,evolve,coefficients
from orchestra_core.benchmarks import deterministic_report,generate
from orchestra_core.prompts import PromptGenome,mutate,crossover,assess
from orchestra_core.portable import Leases,spec,execute,verify_result,write_package,read_package,import_result
from orchestra_core.computations import rational,sat_count,exhaustive_sat,matrix


HOST={'ram_available_bytes':16*GIB,'disk_free_bytes':2*GIB,'gpu':[{'total_bytes':16*GIB,'free_bytes':15*GIB}]}


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.root=Path(self.temp.name)
        self.store=Store(self.root/'db.sqlite3'); self.project=self.store.project('test','objective'); self.run=self.store.run(self.project,{})
    def tearDown(self): self.store.close(); self.temp.cleanup()

    def test_limits_and_model_fit(self):
        with self.assertRaises(ValueError): Limits(cpu_workers=100)
        model=Model('small','digest',4*GIB,8192,('completion',),kv_per_token=65536)
        self.assertTrue(placement(model,HOST,[],Limits(),1000)['eligible'])
        self.assertFalse(placement(replace(model,capabilities=('embedding',)),HOST,[],Limits(),1000)['eligible'])
        self.assertFalse(placement(replace(model,weight_bytes=32*GIB),HOST,[],Limits(),1000)['eligible'])
        self.assertFalse(placement(model,HOST,[],Limits(),9000)['eligible'])
        with self.assertRaises(ValueError): OllamaRuntime('https://example.com')

    def test_model_feedback_and_budget(self):
        h=ModelHistory(self.store.db); a=Model('a','a',GIB,4096,('completion',)); b=Model('b','b',2*GIB,4096,('completion',))
        h.feedback('coding',a,.2,1,{}); h.feedback('coding',b,1,2,{})
        p={'resident':False,'placement_estimate':'gpu','estimated_host_bytes':1}
        self.assertEqual(rank([(a,p),(b,p)],h,'coding','accuracy')[0][0],b)
        self.assertEqual(rank([(a,p),(b,p)],h,'coding','smallest')[0][0],a)
        limits=Limits(model_calls=1,output_tokens=64)
        self.assertTrue(h.reserve(self.run,limits,10,32)); self.assertFalse(h.reserve(self.run,limits,10,32))
        h.feedback('coding',a,0,1,{},'unavailable'); self.assertTrue(h.blocked(a))

    def test_router_failover_and_residency(self):
        a=Model('a','a',GIB,4096,('completion',)); b=Model('b','b',2*GIB,4096,('completion',))
        class Runtime:
            def __init__(self): self.resident=[]; self.unloaded=[]
            def discover(self): return [a,b]
            def running(self): return self.resident
            def unload(self,name): self.unloaded.append(name); self.resident=[]
            def chat(self,model,messages,context,output,keep,timeout,schema):
                if model=='a': raise ModelFailure('unavailable',True)
                self.resident=[{'name':model,'size':100,'size_vram':100,'context_length':context}]
                return {'message':{'content':'{"answer":1}'},'prompt_eval_count':4,'eval_count':5}
        runtime=Runtime(); history=ModelHistory(self.store.db)
        with Router(runtime,history,self.run,Limits(),strategy='smallest',host=lambda:HOST) as router:
            _,metrics,attempts=router.ask('test',[{'role':'user','content':'answer'}],verify=lambda _:1)
            self.assertEqual(metrics['placement'],'gpu'); self.assertEqual(len(attempts),2)
        self.assertIn('b',runtime.unloaded)

    def test_memory_exact_and_project_isolation(self):
        other=self.store.project('other','another')
        self.store.remember(self.project,'constraint','2^-24 exact','official',['math'],True,True)
        self.store.remember(other,'fact','PRIVATE OTHER','source',['math'],True)
        packet,_=self.store.packet(self.project,'math',300)
        self.assertIn('2^-24',packet); self.assertNotIn('PRIVATE',packet)
        with self.assertRaises(ValueError): self.store.packet(self.project,'math',1)
        with self.assertRaises(ValueError): self.store.remember(self.project,'hypothesis','not proven','model',[],False,True)

    def test_controller_dependencies_and_resume(self):
        registry=Registry(); registry.register('echo',lambda inputs,deps,check: {'value':inputs.get('value',sum(v['value'] for v in deps.values()))},lambda i,d,o: 'value' in o)
        controller=Controller(self.store,self.run,registry,self.root,Limits(seconds=20,ram_reserve=0,disk_reserve=0))
        controller.add([Task('a','echo','a',{'value':2}),Task('b','echo','b',{'value':3}),Task('c','echo','c',{},('a','b'))])
        with self.assertRaises(ValueError): controller.add([Task('d','echo','d',{},('e',)),Task('e','echo','e',{},('d',))])
        (self.root/'STOP').touch(); self.assertEqual(controller.execute(),'paused'); (self.root/'STOP').unlink()
        self.assertEqual(controller.execute(),'completed'); self.assertEqual(json.loads(next(r['result'] for r in controller.status() if r['id']=='c'))['value'],5)
        self.assertEqual(controller.execute(),'completed'); self.assertTrue(all(r['attempts']==1 for r in controller.status()))

    def test_generation_and_verification(self):
        r=deterministic_report(1729); self.assertEqual((r['correct'],r['total']),(81,81))
        self.assertEqual({case.split for case in generate()},{'train','validation','heldout'})
        for p in (Polynomial(),SortNetwork()):
            result=evolve(p,self.store,self.run,population=4,generations=1)
            self.assertTrue(result['verified']); self.assertTrue(p.evaluate(result['winner']['code'])['verified'])
            self.assertGreaterEqual(result['improvement_operations'],0)
        self.assertFalse(Polynomial().validate(['__import__','x',1])); self.assertFalse(SortNetwork().validate([[0,999]]))

    def test_prompt_objects(self):
        import random
        a=PromptGenome('solve'); b=PromptGenome('review',topology='critic'); self.assertIsInstance(mutate(crossover(a,b,random.Random(1)),random.Random(2)),PromptGenome)
        batch=generate()[:3]; count,_=assess(json.dumps({c.id:c.expected for c in batch}),batch); self.assertEqual(count,3)

    def test_deterministic_worker_registry(self):
        self.assertEqual(rational({'a':'1/3','b':'2/5','op':'+'},lambda:None),{'numerator':11,'denominator':15})
        data={'width':3,'clauses':[[1,2],[-2,3]]}
        self.assertEqual(sat_count(data,lambda:None)['count'],exhaustive_sat(data))
        self.assertEqual(matrix({'a':[[1,2]],'b':[[3],[4]]},lambda:None),{'matrix':[[11]]})

    def test_cli_normal_entrypoint(self):
        from orchestra_core.cli import main
        code=main(['--state',str(self.root/'cli'),'run','--project','benchmark','--profile','quick'])
        self.assertEqual(code,0)
        files=list((self.root/'cli').glob('*.json')); self.assertEqual(len(files),1)
        report=json.loads(files[0].read_text()); self.assertEqual(report['status'],'completed')

    def test_portable_and_leases(self):
        job=spec('benchmark'); file=self.root/'job.zip'; write_package(file,'job',job); self.assertEqual(read_package(file,'job'),job)
        bundle=execute(job,self.root/'worker'); self.assertTrue(verify_result(bundle))
        result_file=self.root/'result.zip'; write_package(result_file,'result',bundle)
        receipt=import_result(result_file,self.root/'archive',self.root/'desktop')
        self.assertEqual(receipt['job_id'],bundle['job_id'])
        self.assertEqual(import_result(result_file,self.root/'archive',self.root/'desktop')['memory_id'],receipt['memory_id'])
        q=Leases(self.root/'queue.sqlite3'); q.register('a',['cpu','benchmark']); q.register('b',['cpu','benchmark']); key=q.enqueue(job); self.assertEqual(q.enqueue(job),key)
        lease=q.claim('a'); self.assertIsNone(q.claim('b')); self.assertTrue(q.heartbeat(key,'a',lease['token']))
        self.assertFalse(q.complete(key,'b',lease['token'],bundle)); self.assertTrue(q.complete(key,'a',lease['token'],bundle)); self.assertIsNone(q.claim('b')); q.close()

    def test_lease_expiration(self):
        q=Leases(self.root/'q.sqlite3'); q.register('a',['cpu','benchmark']); q.register('b',['cpu','benchmark']); key=q.enqueue(spec('benchmark'))
        old=q.claim('a');
        with q.db:q.db.execute('UPDATE jobs SET expires=0 WHERE id=?',(key,))
        new=q.claim('b'); self.assertNotEqual(old['token'],new['token']);self.assertFalse(q.heartbeat(key,'a',old['token']));q.close()

if __name__=='__main__': unittest.main()
