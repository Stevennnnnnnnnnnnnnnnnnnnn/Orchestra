"""Project-scoped SQLite state, provenance, and exact context retrieval."""
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path


def canonical(value): return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)

def identity(value): return hashlib.sha256(canonical(value).encode()).hexdigest()


class Store:
    def __init__(self,path):
        self.path=Path(path); self.path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.path,timeout=10)
        self.db.row_factory=sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL'); self.db.execute('PRAGMA foreign_keys=ON')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY, objective TEXT NOT NULL, created REAL);
        CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, project TEXT REFERENCES projects(id), config TEXT, status TEXT, created REAL);
        CREATE TABLE IF NOT EXISTS tasks(run TEXT REFERENCES runs(id), id TEXT, spec TEXT NOT NULL, status TEXT NOT NULL,
          result TEXT, actual TEXT, attempts INTEGER DEFAULT 0, failures TEXT DEFAULT '[]', PRIMARY KEY(run,id));
        CREATE TABLE IF NOT EXISTS memory(project TEXT REFERENCES projects(id), id TEXT, kind TEXT, body TEXT,
          provenance TEXT NOT NULL, verified INTEGER, exact INTEGER, tags TEXT, version INTEGER, created REAL, expires REAL,
          PRIMARY KEY(project,id));
        CREATE TABLE IF NOT EXISTS trials(run TEXT REFERENCES runs(id), problem TEXT, id TEXT, parents TEXT, code TEXT,
          fitness TEXT, generation INTEGER, PRIMARY KEY(run,problem,id));
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,run TEXT, at REAL, kind TEXT, payload TEXT);
        ''')

    def close(self): self.db.close()

    def project(self,kind,objective):
        key=identity([kind,objective]);
        with self.db: self.db.execute('INSERT OR IGNORE INTO projects VALUES(?,?,?)',(key,objective,time.time()))
        return key

    def run(self,project,config):
        key=identity([project,config,time.time_ns()])
        with self.db: self.db.execute('INSERT INTO runs VALUES(?,?,?,?,?)',(key,project,canonical(config),'pending',time.time()))
        return key

    def event(self,run,kind,payload):
        with self.db: self.db.execute('INSERT INTO events(run,at,kind,payload) VALUES(?,?,?,?)',(run,time.time(),kind,canonical(payload)))

    def remember(self,project,kind,body,provenance,tags=(),verified=False,exact=False,version=1,expires=None):
        if kind not in {'fact','hypothesis','proof','failure','algorithm','source','prompt','model','decision','question','receipt','dataset','lineage','constraint'}:
            raise ValueError('memory category')
        if not provenance or len(body)>200000 or type(body)!=str: raise ValueError('bounded sourced memory required')
        if exact and not verified: raise ValueError('exact records require verification')
        key=identity([kind,body,provenance,version])
        with self.db: self.db.execute('INSERT OR IGNORE INTO memory VALUES(?,?,?,?,?,?,?,?,?,?,?)',
             (project,key,kind,body,provenance,int(verified),int(exact),canonical(sorted(tags)),version,time.time(),expires))
        return key

    def packet(self,project,query,budget=6000,full=False):
        rows=[dict(r) for r in self.db.execute('SELECT * FROM memory WHERE project=? AND (expires IS NULL OR expires>?) ORDER BY id',(project,time.time()))]
        terms=set(re.findall(r'\w+',query.lower()))
        def line(r): return f"[{r['kind']} {'verified' if r['verified'] else 'unverified'}] {r['body']} (source {r['provenance']}; id {r['id'][:12]})"
        required=[r for r in rows if r['exact'] or r['kind']=='constraint']
        if any(not r['verified'] for r in required): raise ValueError('Unverified constraint')
        selected=[line(r) for r in required]
        if len('\n'.join(selected))>budget: raise ValueError('Exact context exceeds budget')
        def relevance(r): return len(terms & set(re.findall(r'\w+', (r['tags']+' '+r['body']).lower())))
        others=sorted((r for r in rows if r not in required),key=lambda r:(-relevance(r),-r['verified'],r['id']))
        for r in others:
            if not full and not relevance(r): continue
            item=line(r)
            if len('\n'.join([*selected,item]))<=budget: selected.append(item)
        packet='\n'.join(selected)
        return packet,{'chars':len(packet),'full_chars':len('\n'.join(map(line,rows))),'records':len(selected),'available_records':len(rows)}

    def candidate(self,run,problem,code,parents,fitness,generation):
        key=identity([problem,code])
        with self.db: self.db.execute('INSERT OR IGNORE INTO trials VALUES(?,?,?,?,?,?,?)',
            (run,problem,key,canonical(parents),canonical(code),canonical(fitness),generation))
        return key

    def checkpoint(self,destination):
        destination=Path(destination)
        with sqlite3.connect(destination) as target: self.db.backup(target)

    def integrity(self): return self.db.execute('PRAGMA integrity_check').fetchone()[0]
