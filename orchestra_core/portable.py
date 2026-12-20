"""Restricted portable generic jobs and transactional local leases; no network listener."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sqlite3
import shutil
import time
import uuid
import zipfile
from .benchmarks import deterministic_report, generate, correct
from .evolve import PROBLEMS,evolve
from .resources import Limits
from .store import Store,canonical,identity


def spec(kind,seed=1729,problem=None,population=24,generations=24):
    if kind not in ('benchmark','evolution') or any(type(v)!=int for v in (seed,population,generations)) or not 1<=population<=64 or not 0<=generations<=100: raise ValueError('Unsupported job')
    if kind=='evolution' and problem not in PROBLEMS: raise ValueError('Unknown problem')
    if kind=='benchmark' and problem is not None: raise ValueError('Benchmark has no problem selector')
    return {'version':1,'kind':kind,'seed':seed,'problem':problem,'population':population,'generations':generations}


def validate_spec(value):
    if not isinstance(value,dict) or value.get('version')!=1: raise ValueError('Job version')
    checked=spec(value['kind'],value['seed'],value['problem'],value['population'],value['generations'])
    if checked!=value: raise ValueError('Unexpected job fields')
    return checked


def write_package(path,kind,payload):
    raw=canonical(payload).encode(); manifest={'kind':kind,'sha256':hashlib.sha256(raw).hexdigest(),'size':len(raw)}
    if len(raw)>8*1024**2: raise ValueError('Portable payload exceeds 8 MiB; reduce job budget')
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED) as z:
        z.writestr('manifest.json',canonical(manifest)); z.writestr('payload.json',raw)


def read_package(path,kind):
    with zipfile.ZipFile(path) as z:
        infos=z.infolist()
        if sorted(i.filename for i in infos)!=['manifest.json','payload.json'] or any(i.file_size>8*1024**2 for i in infos): raise ValueError('Invalid package structure')
        manifest=json.loads(z.read('manifest.json')); raw=z.read('payload.json')
        if manifest!={'kind':kind,'sha256':hashlib.sha256(raw).hexdigest(),'size':len(raw)}: raise ValueError('Package integrity')
        return json.loads(raw)


class Leases:
    def __init__(self,path):
        self.db=sqlite3.connect(path,timeout=10); self.db.row_factory=sqlite3.Row
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS workers(id TEXT PRIMARY KEY,capabilities TEXT,last_seen REAL);
        CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,spec TEXT,status TEXT,worker TEXT,token TEXT,expires REAL,attempts INTEGER DEFAULT 0,result TEXT);
        ''')
    def close(self): self.db.close()
    def register(self,worker,capabilities):
        if not worker or len(worker)>100 or not set(capabilities)<={'cpu','benchmark','evolution'}: raise ValueError('Worker identity/capabilities')
        with self.db: self.db.execute('INSERT OR REPLACE INTO workers VALUES(?,?,?)',(worker,canonical(capabilities),time.time()))
    def enqueue(self,job):
        validate_spec(job); key=identity(job)
        with self.db: self.db.execute('INSERT OR IGNORE INTO jobs(id,spec,status) VALUES(?,?,?)',(key,canonical(job),'pending'))
        return key
    def claim(self,worker,seconds=30):
        if not 1<=seconds<=600: raise ValueError('Lease duration')
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            row=self.db.execute('SELECT * FROM workers WHERE id=?',(worker,)).fetchone()
            if not row: raise ValueError('Unknown worker')
            caps=json.loads(row['capabilities']); now=time.time()
            self.db.execute('UPDATE jobs SET status="failed" WHERE status="leased" AND expires<=? AND attempts>=3',(now,))
            for job in self.db.execute('SELECT * FROM jobs WHERE status="pending" OR (status="leased" AND expires<=?) ORDER BY id',(now,)):
                data=json.loads(job['spec'])
                if data['kind'] not in caps or 'cpu' not in caps: continue
                token=uuid.uuid4().hex
                self.db.execute('UPDATE jobs SET status="leased",worker=?,token=?,expires=?,attempts=attempts+1 WHERE id=?',(worker,token,now+seconds,job['id']))
                return {'id':job['id'],'token':token,'spec':data,'expires':now+seconds}
        return None
    def heartbeat(self,job,worker,token,seconds=30):
        if not 1<=seconds<=600: raise ValueError('Lease duration')
        now=time.time()
        with self.db:
            changed=self.db.execute('UPDATE jobs SET expires=? WHERE id=? AND worker=? AND token=? AND status="leased" AND expires>?',(now+seconds,job,worker,token,now))
            self.db.execute('UPDATE workers SET last_seen=? WHERE id=?',(now,worker)); return changed.rowcount==1
    def complete(self,job,worker,token,result):
        verify_result(result)
        if identity(result['spec'])!=job: raise ValueError('Wrong result job')
        with self.db:
            changed=self.db.execute('UPDATE jobs SET status="done",result=? WHERE id=? AND worker=? AND token=? AND status="leased" AND expires>?',(canonical(result),job,worker,token,time.time()))
            return changed.rowcount==1


def execute(job,state,check=lambda:None):
    validate_spec(job); state=Path(state); state.mkdir(parents=True,exist_ok=True)
    store=Store(state/'research.sqlite3'); deadline=time.monotonic()+180
    def bounded():
        check()
        if time.monotonic()>deadline: raise InterruptedError('Portable runtime limit')
    try:
        project=store.project('portable',identity(job)); existing=store.db.execute('SELECT id FROM runs WHERE project=? ORDER BY created LIMIT 1',(project,)).fetchone()
        run=existing[0] if existing else store.run(project,job)
        if job['kind']=='benchmark': result=deterministic_report(job['seed'],bounded)
        else: result=evolve(PROBLEMS[job['problem']],store,run,bounded,job['seed'],job['population'],job['generations'])
        lineage=[{'id':r['id'],'parents':json.loads(r['parents']),'code':json.loads(r['code']),'fitness':json.loads(r['fitness']),'generation':r['generation']}
                 for r in store.db.execute('SELECT * FROM trials WHERE run=? ORDER BY generation,rowid',(run,))]
        return {'spec':job,'job_id':identity(job),'result':result,'run':run,'lineage':lineage}
    finally: store.close()


def verify_result(bundle):
    job=validate_spec(bundle['spec'])
    if bundle['job_id']!=identity(job): raise ValueError('Result ID mismatch')
    result=bundle['result']
    if job['kind']=='benchmark':
        cases={c.id:c for c in generate(job['seed'])}; rows=result['cases']
        if len(rows)!=len(cases) or {r['case']['id'] for r in rows}!=set(cases): raise ValueError('Incomplete benchmark result')
        if not all(correct(cases[row['case']['id']],row['answer']) for row in rows): raise ValueError('Benchmark verification failed')
    else:
        p=PROBLEMS[job['problem']]; winner=result['winner']; base=result['baseline']
        if base['code']!=p.initial() or base['fitness']!=p.evaluate(base['code']) or winner['fitness']!=p.evaluate(winner['code']) or not winner['fitness']['verified']:
            raise ValueError('Algorithm verification failed')
        if result['generated_python']!=p.render(winner['code']): raise ValueError('Artifact source mismatch')
        lineage=bundle.get('lineage',[]); ids={row['id'] for row in lineage}
        if len(ids)!=len(lineage) or winner['id'] not in ids: raise ValueError('Lineage missing or duplicated')
        for row in lineage:
            if row['id']!=identity([p.name,row['code']]) or not p.validate(row['code']) or not set(row['parents'])<=ids: raise ValueError('Invalid candidate lineage')
    return True


def import_result(path,archive,state):
    bundle=read_package(path,'result'); verify_result(bundle)
    digest=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    archive=Path(archive); archive.mkdir(parents=True,exist_ok=True)
    target=archive/(bundle['job_id']+'-'+digest[:16]+'.zip')
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest()!=digest: raise ValueError('Archive collision')
    else: shutil.copy2(path,target)
    store=Store(Path(state)/'research.sqlite3')
    try:
        project=store.project('portable-import',bundle['job_id'])
        summary={'job_id':bundle['job_id'],'result_sha256':digest,'archived_file':target.name,'scope':'independently rechecked portable result; imported lineage provenance'}
        key=store.remember(project,'receipt',canonical(summary),'portable result '+digest,['portable'],True)
        return {**summary,'memory_id':key}
    finally: store.close()


def main(argv=None):
    parser=argparse.ArgumentParser(prog='orchestra portable'); sub=parser.add_subparsers(dest='command',required=True)
    create=sub.add_parser('create'); create.add_argument('--kind',choices=('benchmark','evolution'),required=True); create.add_argument('--problem',choices=PROBLEMS); create.add_argument('--seed',type=int,default=1729); create.add_argument('--output',type=Path,required=True)
    worker=sub.add_parser('run'); worker.add_argument('--job',type=Path,required=True); worker.add_argument('--state',type=Path,required=True); worker.add_argument('--output',type=Path,required=True)
    verify=sub.add_parser('verify'); verify.add_argument('--result',type=Path,required=True)
    imp=sub.add_parser('import'); imp.add_argument('--result',type=Path,required=True); imp.add_argument('--archive',type=Path,required=True); imp.add_argument('--state',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.command=='create': write_package(args.output,'job',spec(args.kind,args.seed,args.problem))
    elif args.command=='run':
        job=read_package(args.job,'job'); result=execute(job,args.state); verify_result(result); write_package(args.output,'result',result)
    elif args.command=='verify': verify_result(read_package(args.result,'result')); print('Independent portable result verification PASS')
    else: print(json.dumps(import_result(args.result,args.archive,args.state),indent=2))
    return 0


if __name__=='__main__': raise SystemExit(main())
