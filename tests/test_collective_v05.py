import json,random,tempfile,unittest
from pathlib import Path
from dataclasses import replace
from orchestra_core.safe_program import Policy,execute,validate,render
from orchestra_core.collective import Agent,Strategy,Evaluator,mutate,crossover,search,scoped
from orchestra_core.semantic import HybridMemory,normalize
from orchestra_core.store import Store
from orchestra_core.benchmarks import generate
from orchestra_core.expanded_problems import EXPANDED
from orchestra_core.resources import Limits
from orchestra_core.autonomous import execute_session
from orchestra_core.inference import ModelHistory,Model,rank


class FakeRouter:
    def __init__(self,cases):self.cases={c.id:c.expected for c in cases};self.calls=0;self.limits=Limits()
    def ask(self,category,messages,output,schema,verify,**kw):
        self.calls+=1;request=json.loads(messages[-1]['content'].splitlines()[-1]);answers={key:self.cases[key] for key in request['questions']};raw=json.dumps(answers)
        return raw,{'model':kw.get('model_name') or 'fake','input_tokens':50,'output_tokens':20,'seconds':1,'reward':verify(raw)},[]


class V05Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.path=Path(self.temp.name);self.store=Store(self.path/'db.sqlite3');self.project=self.store.project('test','objective');self.run=self.store.run(self.project,{})
    def tearDown(self):self.store.close();self.temp.cleanup()

    def test_safe_expression(self):
        code=['xor',['and','a','b'],['not','c']]
        self.assertEqual(execute(code,{'a':1,'b':1,'c':0}),0)
        self.assertIn('def evolved',render(code,('a','b','c')))
        self.assertEqual(execute(['if',1,4,['*',100,100]],{},Policy(max_abs=100)),4)

    def test_adversarial_programs(self):
        for bad in (['__import__','os'],['call','subprocess.run'],['attribute','x','__class__'],['network','http://a'],['open','file'],['*',10**30,2],['+',True,1],['+',1.2,2],['if',1,2],['x',1]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):execute(bad,{'x':1})
        with self.assertRaises(ValueError):execute(['*',100,100],{},Policy(max_abs=100))
        with self.assertRaises(ValueError):execute(['+',1,2],{},Policy(max_steps=2))
        tree=0
        for _ in range(20):tree=['not',tree]
        with self.assertRaises(ValueError):execute(tree,{})
        with self.assertRaises(ValueError):render('x);open(',('x);open(',))
        cyclic=['not',None];cyclic[1]=cyclic
        with self.assertRaises(ValueError):validate(cyclic,())

    def test_topology_cycle_and_mutation(self):
        with self.assertRaises(ValueError):Strategy((Agent(parents=(0,)),))
        with self.assertRaises(ValueError):Strategy((Agent(),),recursion=1)
        with self.assertRaises(ValueError):Strategy((Agent(),),merge='verified')
        a=Strategy((Agent(model='a'),Agent('critic','b',(0,))))
        b=Strategy((Agent('solver','a',scope='math'),Agent('programmer','b',scope='code')))
        rng=random.Random(7)
        for _ in range(40):
            child=mutate(crossover(a,b,rng),rng,('a','b'));self.assertEqual(Strategy.from_data(child.data()),child)
            self.assertLessEqual(len(child.agents),4)

    def test_scope_partition(self):
        cases=[next(c for c in generate() if c.category==category) for category in sorted({c.category for c in generate()})]
        groups=[{c.id for c in scoped(cases,scope)} for scope in ('math','code','logic')]
        self.assertEqual(sum(map(len,groups)),9);self.assertEqual(len(set.union(*groups)),9)

    def test_collective_execution_cache_and_tool(self):
        cases=generate();batch=cases[:3];router=FakeRouter(cases);e=Evaluator(self.store,self.project,self.run,router)
        g=Strategy((Agent('solver','fake'),Agent('critic','fake',(0,))))
        key,f=e.evaluate(g,batch,'train');self.assertEqual(f['correct'],3);self.assertEqual(router.calls,2)
        again,fit=e.evaluate(g,batch,'train');self.assertEqual(key,again);self.assertEqual(f,fit);self.assertEqual(router.calls,2)
        _,tool=e.evaluate(Strategy((Agent('tool'),)),batch,'tool');self.assertEqual(tool['tokens'],0);self.assertEqual(tool['correct'],3);self.assertEqual(router.calls,2)

    def test_actual_search_persists_lineage(self):
        cases=generate();router=FakeRouter(cases);e=Evaluator(self.store,self.project,self.run,router)
        result=search(e,['fake'],generations=1,population=1)
        self.assertEqual(result['train_candidates'],4);self.assertTrue(result['training_pareto'])
        self.assertGreater(self.store.db.execute('SELECT count(*) FROM collective_lineage').fetchone()[0],0)
        self.assertTrue(all(r['fitness']['correct']<=r['fitness']['total'] for r in result['rows']))

    def test_retrieval_isolation_provenance_and_cache(self):
        h=HybridMemory(self.store);other=self.store.project('other','private');artifact={'name':'note.txt','sha256':'a'*64}
        self.store.remember(self.project,'constraint','exact guard 123','test',[],True,True)
        a=h.add_document(self.project,'cats','cats are animals','note1',artifact,True)[0]
        self.assertEqual(h.add_document(self.project,'duplicate','cats are animals','note2',None,True)[0],a)
        b=h.add_document(self.project,'dogs','dogs are animals','note3',None,True)[0]
        h.add_document(other,'secret','cats private secret','private')
        class Embedder:
            digest='test-digest';batch=12;calls=0
            def embed(self,texts):self.calls+=1;return [[1.,0.] if 'cats' in t else [0.,1.] for t in texts]
        emb=Embedder();self.assertEqual(h.index(self.project,emb)['embedded'],2);self.assertEqual(h.index(self.project,emb)['cached'],2);self.assertEqual(emb.calls,1)
        rows=h.search(self.project,'feline','semantic',[1.,0.],emb.digest,k=1);self.assertEqual(rows[0]['id'],a)
        self.assertEqual(h.search(self.project,'dogs','keyword',k=1)[0]['id'],b)
        self.assertEqual(h.search(self.project,'cats','semantic',[1.,0.],'wrong-digest'),[])
        packet,ids=h.packet(self.project,rows);self.assertIn('exact guard 123',packet);self.assertIn('note2',packet);self.assertNotIn('private',packet)
        with self.assertRaises(ValueError):h.packet(self.project,rows,1)
        with self.assertRaises(ValueError):normalize([0.,0.])
        with self.assertRaises(ValueError):normalize([float('nan')])

    def test_expanded_constructive_verification(self):
        for name,p in EXPANDED.items():
            with self.subTest(name=name):
                initial=p.evaluate(p.initial());winner=p.construct(lambda:None);fit=p.evaluate(winner)
                self.assertTrue(initial['verified']);self.assertTrue(fit['verified']);self.assertLess(fit['operations'],initial['operations'])

    def test_root_and_graph_heldout(self):
        p=EXPANDED['square-root-method'];winner=p.construct(lambda:None)
        import math
        for x in (1e-6,1.1,3.,999999.):self.assertLessEqual(abs(p.execute(winner,x)[0]-math.sqrt(x)),1e-10*math.sqrt(x))
        graph=EXPANDED['dag-relaxation-order'];weights=[-2,5,1,3,-4,6,2]
        self.assertEqual(graph.execute(graph.construct(lambda:None),weights),graph.execute(graph.initial(),weights))

    def test_portfolio_pause_resume(self):
        limits=Limits(seconds=20,population=3,generations=1,ram_reserve=0,disk_reserve=0);(self.path/'STOP').touch()
        r=execute_session(self.store,self.run,self.path,limits,rounds=1);self.assertEqual(r['status'],'paused');(self.path/'STOP').unlink()
        r=execute_session(self.store,self.run,self.path,limits,rounds=1);self.assertEqual(r['status'],'completed');self.assertEqual(len(r['rounds']),1)
        r2=execute_session(self.store,self.run,self.path,limits,rounds=1);self.assertEqual(r['rounds'],r2['rounds'])

    def test_profile_routing_cost(self):
        h=ModelHistory(self.store.db);a=Model('a','a',10,4096,('completion',));b=Model('b','b',20,4096,('completion',))
        h.feedback('capability-math',a,.1,10,{'load_seconds':9});h.feedback('capability-math',b,1,2,{'load_seconds':1})
        self.assertEqual(h.stats('collective-mathematician',b)['reward'],1)
        rows=[(a,{'resident':False,'placement_estimate':'gpu','estimated_host_bytes':1}),(b,{'resident':True,'placement_estimate':'gpu','estimated_host_bytes':2})]
        self.assertEqual(rank(rows,h,'collective-mathematician','cost-bandit')[0][0],b)


if __name__=='__main__':unittest.main()
