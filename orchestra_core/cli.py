"""Local-first CLI for generic research projects and reproducible benchmarks."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict,replace
import json
import os
from pathlib import Path
import sys
import time

from .resources import Limits,snapshot
from .store import Store,canonical
from .controller import Controller,Task
from .benchmarks import registry
from .evolve import PROBLEMS,evolve
from .inference import ModelHistory,OllamaRuntime,Router,ModelFailure
from .prompts import benchmark
from .admission import AdmittedRuntime, load_admission

PROFILES={'quick':Limits(seconds=90,population=12,generations=12,model_calls=4),
          'interactive':Limits(seconds=300,population=24,generations=24),
          'standard':Limits(seconds=900,population=32,generations=50),
          'extended':Limits(seconds=3600,population=48,generations=120,model_calls=60),
          'overnight':Limits(seconds=8*3600,population=64,generations=300,model_calls=0),
          'cpu-only':Limits(seconds=600,population=32,generations=50,model_calls=0)}


@contextmanager
def lock(path):
    with open(path,'a+b') as handle:
        if handle.tell()==0: handle.write(b'0'); handle.flush()
        handle.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc: raise RuntimeError('Another controller owns this state') from exc
        try: yield
        finally:
            handle.seek(0)
            if os.name=='nt': msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else: fcntl.flock(handle,fcntl.LOCK_UN)


def get_limits(profile,config=None):
    base=asdict(PROFILES[profile]);
    if config: base.update(json.loads(config.read_text(encoding='utf8')))
    return Limits(**base)


def make_registry(store,run,limits):
    from .computations import register
    r=register(registry())
    def optimize(inputs,_,check):
        child=Store(store.path)
        try:
            p=PROBLEMS[inputs['problem']]
            return evolve(p,child,run,check,seed=inputs.get('seed',41),population=limits.population,generations=limits.generations)
        finally: child.close()
    def verify(inputs,_,result):
        p=PROBLEMS[inputs['problem']]
        return result['verified'] and p.evaluate(result['winner']['code'])==result['winner']['fitness']
    r.register('evolution',optimize,verify)
    r.register('aggregate',lambda _,deps,check:{'results':{k:{'verified':True,'improvement_operations':v.get('improvement_operations')} for k,v in deps.items()}},
               lambda _,deps,out:len(out['results'])==len(deps))
    return r


def run_tasks(store,state,run,config):
    limits=Limits(**config['limits']); registry=make_registry(store,run,limits)
    controller=Controller(store,run,registry,state,limits)
    tasks=[]
    if config['project'] in ('all','benchmark'):
        tasks.append(Task('benchmark','deterministic-benchmark','Evaluate independently generated benchmark cases',{'seed':config['seed']},seconds=min(60,limits.seconds)))
        tasks.append(Task('rational','exact-rational','Verify exact rational arithmetic',{'a':'17/23','b':'5/7','op':'*'}))
        tasks.append(Task('sat','sat-count','Count and independently check satisfying assignments',{'width':5,'clauses':[[1,-2],[2,3],[-3,4],[5,-1]]}))
        tasks.append(Task('matrix','matrix-multiply','Verify integer matrix multiplication',{'a':[[1,2,3],[4,5,6]],'b':[[7,8],[9,10],[11,12]]}))
    if config['project'] in ('all','algorithms'):
        for name in PROBLEMS:
            tasks.append(Task(name,'evolution','Evolve executable '+name,{'problem':name,'seed':config['seed']},seconds=limits.seconds,ram_bytes=128*1024**2))
    tasks.append(Task('summary','aggregate','Aggregate verified evidence',{},tuple(t.id for t in tasks),priority=-1))
    controller.add(tasks); result=controller.execute()
    report={'run_id':run,'status':result,'tasks':controller.status(),'integrity':store.integrity(),'spending_usd':0}
    report_path=state/(run+'.json'); report_path.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({'run_id':run,'status':result,'report':str(report_path),'tasks':[{k:t[k] for k in ('id','status','attempts')} for t in report['tasks']]},indent=2))
    return 0 if result=='completed' else 1


def run_model(store,state,run,config,project):
    limits=Limits(**config['limits']); models=config['models']
    print('Run ID:',run,flush=True)
    with store.db: store.db.execute('UPDATE runs SET status="running" WHERE id=?',(run,))
    try:
        import tempfile
        with lock(Path(tempfile.gettempdir())/'orchestra-local-inference.lock'):
            with Router(AdmittedRuntime(config['endpoint'],config['admitted']),ModelHistory(store.db),run,limits,config['strategy'],models[0],allowed=models,stop=lambda:(state/'STOP').exists()) as router:
                result=benchmark(store,project,run,router,config['seed'])
        rows=result['rows']; status='completed' if not (state/'STOP').exists() and any(r.get('correct') is not None for r in rows) else 'paused'
    except (ModelFailure,KeyboardInterrupt) as exc:
        result={'error':str(exc) or type(exc).__name__}; status='paused'
    with store.db: store.db.execute('UPDATE runs SET status=? WHERE id=?',(status,run))
    (state/(run+'.json')).write_text(json.dumps({'run_id':run,'status':status,**result},indent=2),encoding='utf8')
    print(json.dumps({'run_id':run,'status':status,'report':str(state/(run+'.json'))})); return int(status!='completed')


def run_collective(store,state,run,config,project):
    from .collective import Evaluator,search
    import tempfile
    limits=Limits(**config['limits']);models=config['models']
    print('Run ID:',run,flush=True)
    with store.db:store.db.execute('UPDATE runs SET status="running" WHERE id=?',(run,))
    try:
        with lock(Path(tempfile.gettempdir())/'orchestra-local-inference.lock'):
            with Router(AdmittedRuntime(config['endpoint'],config['admitted']),ModelHistory(store.db),run,limits,'cost-bandit',models[0],allowed=models,stop=lambda:(state/'STOP').exists()) as router:
                report=search(Evaluator(store,project,run,router,config['seed']),models,config['seed'],config['swarm_generations'],config['swarm_population'])
        status='completed'
    except (ModelFailure,KeyboardInterrupt) as exc:
        report={'error':str(exc) or type(exc).__name__,'checkpointed_trials':[dict(r) for r in store.db.execute('SELECT * FROM trials WHERE run=? AND problem="collective"',(run,))]};status='paused'
    budget=store.db.execute('SELECT * FROM run_budget WHERE run_id=?',(run,)).fetchone()
    with store.db:store.db.execute('UPDATE runs SET status=? WHERE id=?',(status,run))
    path=state/(run+'.json');path.write_text(json.dumps({'run_id':run,'status':status,'reserved_budget':dict(budget) if budget else {},**report},indent=2),encoding='utf8')
    print(json.dumps({'run_id':run,'status':status,'report':str(path)}));return int(status!='completed')


def run_autonomous(store,state,run,config):
    from .autonomous import execute_session
    result=execute_session(store,run,state,Limits(**config['limits']),config['rounds'],config['seed'])
    path=state/(run+'.json');path.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({'run_id':run,'status':result['status'],'rounds':len(result['rounds']),'report':str(path)}));return int(result['status']=='paused')


def main(argv=None):
    parser=argparse.ArgumentParser(prog='orchestra')
    parser.add_argument('--state',type=Path,default=Path('.orchestra'))
    commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('hardware'); commands.add_parser('status'); commands.add_parser('pause'); commands.add_parser('clear-pause')
    commands.add_parser('demo', help='Run the deterministic checkpoint and promotion demonstration')
    for name in ('run','model-benchmark','collective','autonomous'):
        p=commands.add_parser(name); p.add_argument('--profile',choices=PROFILES,default='interactive'); p.add_argument('--config',type=Path); p.add_argument('--seed',type=int,default=1729)
        if name=='run': p.add_argument('--project',choices=('all','benchmark','algorithms'),default='all')
        elif name=='autonomous':p.add_argument('--rounds',type=int,default=10)
        else:
            p.add_argument('--admission', type=Path, required=True, help='Reviewed model name to digest JSON mapping')
            p.add_argument('--endpoint',default='http://127.0.0.1:11434'); p.add_argument('--model',required=True,action='append'); p.add_argument('--strategy',choices=('fixed','smallest','fastest','historical','accuracy','resource','bandit','cost-bandit'),default='fixed')
            if name=='collective':p.add_argument('--swarm-generations',type=int,default=2);p.add_argument('--swarm-population',type=int,default=2)
    models=commands.add_parser('models'); models.add_argument('--endpoint',default='http://127.0.0.1:11434')
    resume=commands.add_parser('resume'); resume.add_argument('run_id')
    report=commands.add_parser('report'); report.add_argument('run_id')
    backup=commands.add_parser('checkpoint'); backup.add_argument('destination',type=Path)
    args=parser.parse_args(argv); state=args.state.resolve(); state.mkdir(parents=True,exist_ok=True)
    if args.command=='hardware': print(json.dumps(snapshot(state),indent=2)); return 0
    if args.command=='models': print(json.dumps([asdict(m) for m in OllamaRuntime(args.endpoint).discover()],indent=2)); return 0
    if args.command=='pause': (state/'STOP').touch(); return 0
    if args.command=='clear-pause': (state/'STOP').unlink(missing_ok=True); return 0
    store=Store(state/'research.sqlite3')
    try:
        if args.command=='status': print(json.dumps([dict(r) for r in store.db.execute('SELECT id,project,status,created FROM runs ORDER BY created DESC')],indent=2)); return 0
        if args.command=='report':
            if not store.db.execute('SELECT 1 FROM runs WHERE id=?',(args.run_id,)).fetchone(): raise ValueError('Unknown run')
            print((state/(args.run_id+'.json')).read_text()); return 0
        if args.command=='checkpoint': store.checkpoint(args.destination); print(store.integrity()); return 0
        with lock(state/'controller.lock'):
            if args.command=='demo':
                from .demo import run_demo
                return run_demo(store,state)
            if args.command=='resume':
                record=store.db.execute('SELECT * FROM runs WHERE id=?',(args.run_id,)).fetchone()
                if not record: raise ValueError('Unknown run')
                config=json.loads(record['config'])
                if config.get('kind')=='demo':
                    raise ValueError('Demo is a scripted exercise; use a new state to rerun')
                if config.get('kind')=='model':
                    if 'models' not in config or not config.get('admitted'): raise ValueError('Older benchmark configuration needs a new admitted run')
                    return run_model(store,state,args.run_id,config,record['project'])
                if config.get('kind')=='collective':
                    if not config.get('admitted'): raise ValueError('Older collective configuration needs a new admitted run')
                    return run_collective(store,state,args.run_id,config,record['project'])
                if config.get('kind')=='autonomous':return run_autonomous(store,state,args.run_id,config)
                return run_tasks(store,state,args.run_id,config)
            limits=get_limits(args.profile,args.config)
            if args.command=='run':
                project=store.project(args.project,'Verified deterministic research'); config={'kind':'deterministic','project':args.project,'seed':args.seed,'limits':asdict(limits)}
                run=store.run(project,config); return run_tasks(store,state,run,config)
            if args.command=='collective':
                admitted=load_admission(args.admission)
                if not set(args.model)<=admitted.keys(): raise ValueError('Requested models must be admitted')
                project=store.project('collective','Verified collaboration evolution');config={'kind':'collective','models':args.model,'admitted':admitted,'seed':args.seed,'limits':asdict(limits),'endpoint':args.endpoint,'swarm_generations':args.swarm_generations,'swarm_population':args.swarm_population}
                return run_collective(store,state,store.run(project,config),config,project)
            if args.command=='autonomous':
                project=store.project('autonomous','Verified deterministic research portfolio');config={'kind':'autonomous','seed':args.seed,'limits':asdict(limits),'rounds':args.rounds}
                return run_autonomous(store,state,store.run(project,config),config)
            admitted=load_admission(args.admission)
            if not set(args.model)<=admitted.keys(): raise ValueError('Requested models must be admitted')
            project=store.project('prompt-benchmark','Objective local model evaluation'); config={'kind':'model','models':args.model,'admitted':admitted,'seed':args.seed,'limits':asdict(limits),'endpoint':args.endpoint,'strategy':args.strategy}
            run=store.run(project,config)
            return run_model(store,state,run,config,project)
    finally: store.close()


if __name__=='__main__': raise SystemExit(main())
