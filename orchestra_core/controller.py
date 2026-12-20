"""Persistent deterministic task DAG. Trusted bounded worker functions only."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass, asdict
import json
import time
from pathlib import Path
from .store import canonical
from .resources import snapshot, Limits


@dataclass(frozen=True)
class Task:
    id:str
    worker:str
    objective:str
    inputs:dict
    dependencies:tuple=()
    parent:str|None=None
    priority:int=0
    capabilities:tuple=('cpu',)
    output_spec:str='JSON'
    verification:str='registered verifier'
    seconds:int=30
    ram_bytes:int=64*1024**2
    condition:tuple|None=None
    retries:int=1

    def __post_init__(self):
        if not self.id or len(self.id)>100 or not self.worker or self.seconds<1 or self.ram_bytes<0 or not 0<=self.retries<=3:
            raise ValueError('Invalid task specification')
        if self.id in self.dependencies or self.parent==self.id: raise ValueError('Self dependency')


class Registry:
    def __init__(self): self.workers={}
    def register(self,name,function,verify,capabilities=('cpu',)):
        if name in self.workers: raise ValueError('Duplicate worker')
        self.workers[name]=(function,verify,set(capabilities))


class Controller:
    def __init__(self,store,run,registry,state,limits=Limits()):
        self.store=store; self.run=run; self.registry=registry; self.state=Path(state); self.state.mkdir(parents=True,exist_ok=True); self.limits=limits

    def add(self,tasks):
        current={row['id']:json.loads(row['spec']) for row in self.store.db.execute('SELECT id,spec FROM tasks WHERE run=?',(self.run,))}
        for task in tasks:
            spec=asdict(task); clean=json.loads(canonical(spec)); existing=current.get(task.id)
            if existing and existing!=clean: raise ValueError('Task ID collision')
            if task.worker not in self.registry.workers: raise ValueError('Unknown worker')
            if not set(task.capabilities)<=self.registry.workers[task.worker][2]: raise ValueError('Worker capability mismatch')
            if task.condition is not None and (len(task.condition)!=3 or task.condition[0] not in task.dependencies): raise ValueError('Condition requires declared dependency')
            current[task.id]=clean
        if len(current)>512: raise ValueError('Task count limit')
        # Validate all references and cycles before insertion, including dynamic subtasks.
        visiting=set(); done=set()
        def visit(key):
            if key in visiting: raise ValueError('Task dependency cycle')
            if key in done: return
            if key not in current: raise ValueError('Unknown dependency '+key)
            visiting.add(key)
            for dep in current[key]['dependencies']: visit(dep)
            parent=current[key].get('parent')
            if parent and parent not in current: raise ValueError('Unknown parent')
            visiting.remove(key); done.add(key)
        for key in current: visit(key)
        for key in current:
            parents=set(); parent=current[key].get('parent')
            while parent:
                if parent in parents or parent==key: raise ValueError('Parent cycle')
                parents.add(parent)
                if len(parents)>self.limits.recursion: raise ValueError('Task recursion limit')
                parent=current[parent].get('parent')
        with self.store.db:
            for task in tasks: self.store.db.execute('INSERT OR IGNORE INTO tasks(run,id,spec,status) VALUES(?,?,?,?)',(self.run,task.id,canonical(asdict(task)),'pending'))

    def status(self):
        return [dict(r) for r in self.store.db.execute('SELECT * FROM tasks WHERE run=? ORDER BY id',(self.run,))]

    def pause_requested(self): return (self.state/'STOP').exists()

    def execute(self):
        deadline=time.monotonic()+self.limits.seconds
        db=self.store.db
        with db:
            db.execute('UPDATE tasks SET status="pending" WHERE run=? AND status="running"',(self.run,))
            db.execute('UPDATE runs SET status="running" WHERE id=?',(self.run,))
        futures={}; final='completed'; halt=False
        def dispatch(spec,outputs,task_deadline):
            start=time.monotonic()
            def check():
                if self.pause_requested() or time.monotonic()>task_deadline: raise InterruptedError('Task deadline or stop')
            check()
            worker,verify,_=self.registry.workers[spec['worker']]
            result=worker(spec['inputs'],outputs,check)
            check()
            if not verify(spec['inputs'],outputs,result): raise ValueError('Verification failed')
            return result,{'seconds':time.monotonic()-start}
        with ThreadPoolExecutor(max_workers=self.limits.cpu_workers) as pool:
            while True:
                rows={r['id']:r for r in self.status()}
                stop=halt or self.pause_requested() or time.monotonic()>=deadline
                if stop: final='paused'
                progressed=False
                host=snapshot(self.state)
                pending=sorted((r for r in rows.values() if r['status']=='pending'),key=lambda r:(-json.loads(r['spec'])['priority'],r['id']))
                for row in pending:
                    if stop or len(futures)>=self.limits.cpu_workers: break
                    spec=json.loads(row['spec']); deps=[rows[d] for d in spec['dependencies']]
                    if any(d['status'] in ('failed','skipped') for d in deps):
                        with db: db.execute('UPDATE tasks SET status="skipped" WHERE run=? AND id=?',(self.run,row['id']))
                        progressed=True; continue
                    if not all(d['status']=='done' for d in deps): continue
                    outputs={d['id']:json.loads(d['result']) for d in deps}
                    if spec['condition']:
                        dep,key,expected=spec['condition']
                        if outputs.get(dep,{}).get(key)!=expected:
                            with db: db.execute('UPDATE tasks SET status="skipped" WHERE run=? AND id=?',(self.run,row['id']))
                            progressed=True; continue
                    reserved=sum(item[1]['ram_bytes'] for item in futures.values())
                    if host['disk_free_bytes']<self.limits.disk_reserve or (host['ram_available_bytes'] or 0)<self.limits.ram_reserve+reserved+spec['ram_bytes']:
                        final='paused'; stop=True; halt=True; break
                    with db: db.execute('UPDATE tasks SET status="running",attempts=attempts+1 WHERE run=? AND id=?',(self.run,row['id']))
                    future=pool.submit(dispatch,spec,outputs,min(deadline,time.monotonic()+spec['seconds'])); futures[future]=(row,spec); progressed=True
                if futures:
                    completed,_=wait(futures,timeout=.25,return_when=FIRST_COMPLETED)
                    for future in completed:
                        row,spec=futures.pop(future)
                        try:
                            result,actual=future.result()
                            # Dynamic children are typed trusted work descriptions, validated before committing parent result.
                            if isinstance(result,dict) and '_children' in result:
                                children=[Task(**{**item,'parent':row['id']}) for item in result['_children']]
                                if len(children)>8: raise ValueError('Child count exceeded')
                                self.add(children)
                            with db: db.execute('UPDATE tasks SET status="done",result=?,actual=? WHERE run=? AND id=?',(canonical(result),canonical(actual),self.run,row['id']))
                        except Exception as exc:
                            failures=json.loads(row['failures']); failures.append({'type':type(exc).__name__,'reason':str(exc)[:300]})
                            again=isinstance(exc,InterruptedError) or row['attempts']<spec['retries']
                            if isinstance(exc,InterruptedError): final='paused'; stop=True; halt=True
                            with db: db.execute('UPDATE tasks SET status=?,failures=? WHERE run=? AND id=?',('pending' if again else 'failed',canonical(failures),self.run,row['id']))
                        progressed=True
                elif stop or not progressed:
                    if any(r['status']=='pending' for r in self.status()): final='paused'
                    break
        if final=='completed' and any(r['status']=='failed' for r in self.status()): final='failed'
        with db: db.execute('UPDATE runs SET status=? WHERE id=?',(final,self.run))
        return final
