"""Project-scoped hybrid retrieval, immutable provenance, and bounded local embeddings."""
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
import re
import struct
import time
from .resources import snapshot,placement,Limits
from .inference import ModelFailure,ModelHistory
from .store import identity,canonical


def terms(text):return re.findall(r'[a-z0-9]+',text.lower())


def normalize(vector):
    if not isinstance(vector,list) or not 1<=len(vector)<=8192 or any(type(x) not in (int,float) or not math.isfinite(x) for x in vector):raise ValueError('Invalid embedding')
    norm=math.sqrt(sum(x*x for x in vector))
    if not norm or not math.isfinite(norm):raise ValueError('Zero or invalid vector')
    return [x/norm for x in vector]


class OllamaEmbedder:
    def __init__(self,runtime,history,run,model='qwen3-embedding:0.6b',limits=Limits(),batch=12,host=snapshot,stop=lambda:False):
        self.runtime=runtime;self.history=history;self.run=run;self.limits=limits;self.host=host;self.stop=stop
        if not 1<=batch<=16:raise ValueError('Embedding batch')
        self.batch=batch;self.metrics=[];self.deadline=time.monotonic()+limits.seconds
        self.model=next((m for m in runtime.discover() if m.name==model and 'embedding' in m.capabilities and m.digest),None)
        if self.model is None:raise ModelFailure('embedding_model_unavailable')
        self.digest=self.model.digest;self.initial={m.get('name',m.get('model')) for m in runtime.running()}
        if self.initial-{model}:raise ModelFailure('other_resident_model')
        self.owned=False

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def close(self):
        if self.owned:
            try:self.runtime.unload(self.model.name)
            except ModelFailure:pass
            self.owned=False

    def embed(self,texts):
        if not texts:return []
        if any(not isinstance(t,str) or not 1<=len(t)<=4000 for t in texts):raise ValueError('Embedding text bounds')
        vectors=[]
        for index in range(0,len(texts),self.batch):
            if self.stop() or time.monotonic()>=self.deadline:raise ModelFailure('paused')
            group=texts[index:index+self.batch];loaded=self.runtime.running();host=self.host()
            if host['disk_free_bytes']<self.limits.disk_reserve:raise ModelFailure('disk_headroom')
            plan=placement(self.model,host,loaded,self.limits,max(len(t.encode()) for t in group)//2+128,purpose='embedding')
            if not plan['eligible']:raise ModelFailure('embedding_resource_headroom')
            if not self.history.reserve(self.run,self.limits,sum(len(t) for t in group),0):raise ModelFailure('run_budget')
            self.owned=self.model.name not in self.initial;start=time.monotonic()
            reply=self.runtime.request('/api/embed',{'model':self.model.name,'input':group,'truncate':False,'keep_alive':self.limits.residency_seconds,'options':{'num_ctx':plan['context']}},max(1,self.deadline-time.monotonic()))
            result=reply.get('embeddings',[])
            if len(result)!=len(group):raise ModelFailure('embedding_count_mismatch')
            cleaned=[normalize(v) for v in result]
            if len({len(v) for v in cleaned})!=1:raise ModelFailure('embedding_dimension_mismatch')
            resident=next((m for m in self.runtime.running() if m.get('name',m.get('model'))==self.model.name),{})
            total=resident.get('size');vram=resident.get('size_vram')
            if total and vram is not None and vram<total and not self.limits.allow_cpu_offload: self.close();raise ModelFailure('unexpected_embedding_cpu_offload')
            self.metrics.append({'items':len(group),'seconds':time.monotonic()-start,'input_tokens':reply.get('prompt_eval_count'),'load_seconds':reply.get('load_duration',0)/1e9,'resident_vram_bytes':vram,'resident_total_bytes':total,'dimensions':len(cleaned[0])})
            vectors.extend(cleaned)
        return vectors


class HybridMemory:
    def __init__(self,store):
        self.store=store;self.db=store.db
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS semantic_docs(project TEXT, memory_id TEXT, content_hash TEXT, parent_id TEXT, PRIMARY KEY(project,memory_id), UNIQUE(project,content_hash), FOREIGN KEY(project,memory_id) REFERENCES memory(project,id));
        CREATE TABLE IF NOT EXISTS semantic_sources(project TEXT, memory_id TEXT, provenance TEXT, artifact TEXT, PRIMARY KEY(project,memory_id,provenance,artifact), FOREIGN KEY(project,memory_id) REFERENCES memory(project,id));
        CREATE TABLE IF NOT EXISTS semantic_vectors(project TEXT, memory_id TEXT, model_digest TEXT, dims INTEGER, vector BLOB, PRIMARY KEY(project,memory_id,model_digest), FOREIGN KEY(project,memory_id) REFERENCES memory(project,id));
        ''')

    def add_document(self,project,title,text,provenance,artifact=None,verified=False,chunk_chars=900):
        if not title or len(title)>200 or len(text)>100000 or not 200<=chunk_chars<=2000 or not text.strip():raise ValueError('Document bounds')
        if artifact is not None and (not isinstance(artifact,dict) or set(artifact)!={'name','sha256'} or not isinstance(artifact['name'],str) or len(artifact['name'])>256 or not re.fullmatch('[0-9a-f]{64}',artifact['sha256'])):raise ValueError('Artifact reference must include SHA-256')
        parent=self.store.remember(project,'source',title,provenance,['document-title'],verified)
        chunks=[];current=''
        for word in text.split():
            if len(word)>chunk_chars:raise ValueError('Oversized document token')
            if len(current)+len(word)+1>chunk_chars:chunks.append(current);current=''
            current=(current+' '+word).strip()
        if current:chunks.append(current)
        ids=[]
        for chunk in chunks:
            # Verified and unverified versions are distinct; duplicate sources are retained as links.
            digest=identity([chunk,verified]);row=self.db.execute('SELECT memory_id FROM semantic_docs WHERE project=? AND content_hash=?',(project,digest)).fetchone()
            key=row[0] if row else self.store.remember(project,'fact' if verified else 'source',chunk,provenance,[title],verified)
            with self.db:
                self.db.execute('INSERT OR IGNORE INTO semantic_docs VALUES(?,?,?,?)',(project,key,digest,parent))
                self.db.execute('INSERT OR IGNORE INTO semantic_sources VALUES(?,?,?,?)',(project,key,provenance,canonical(artifact)))
            ids.append(key)
        return ids

    def documents(self,project):
        return [dict(r) for r in self.db.execute('SELECT m.*,d.parent_id FROM semantic_docs d JOIN memory m ON m.project=d.project AND m.id=d.memory_id WHERE d.project=? AND (m.expires IS NULL OR m.expires>?) ORDER BY m.id',(project,time.time()))]

    def index(self,project,embedder):
        rows=self.documents(project)
        if len(rows)>1000:raise ValueError('Index bound; select a smaller project')
        pending=[r for r in rows if not self.db.execute('SELECT 1 FROM semantic_vectors WHERE project=? AND memory_id=? AND model_digest=?',(project,r['id'],embedder.digest)).fetchone()]
        for at in range(0,len(pending),embedder.batch):
            batch=pending[at:at+embedder.batch];vectors=embedder.embed([r['body'] for r in batch])
            with self.db:
                for r,v in zip(batch,vectors):
                    v=normalize(v);self.db.execute('INSERT OR REPLACE INTO semantic_vectors VALUES(?,?,?,?,?)',(project,r['id'],embedder.digest,len(v),struct.pack('<%sf'%len(v),*v)))
        return {'documents':len(rows),'embedded':len(pending),'cached':len(rows)-len(pending)}

    def search(self,project,query,mode='hybrid',vector=None,digest=None,k=3):
        if mode not in ('keyword','semantic','hybrid','dense-hybrid') or not 1<=k<=20:raise ValueError('Search options')
        rows=self.documents(project);lookup={r['id']:r for r in rows};query_terms=set(terms(query));counts={r['id']:Counter(terms(r['body']+' '+r['tags'])) for r in rows}
        avg=sum(sum(v.values()) for v in counts.values())/max(1,len(rows))
        def lexical(key):
            scores=counts[key];length=sum(scores.values());return sum(math.log(1+(len(rows)-sum(t in c for c in counts.values())+.5)/(sum(t in c for c in counts.values())+.5))*scores[t]*2.2/(scores[t]+1.2*(.25+.75*length/max(1,avg))) for t in query_terms if scores[t])
        lexical_order=sorted(lookup,key=lambda key:(-lexical(key),key));lexical_order=[key for key in lexical_order if lexical(key)>0]
        semantic=[]
        if vector is not None:
            v=normalize(vector)
            for key,dim,packed in self.db.execute('SELECT memory_id,dims,vector FROM semantic_vectors WHERE project=? AND model_digest=?',(project,digest)):
                if key not in lookup:continue
                if dim!=len(v) or len(packed)!=dim*4:raise ValueError('Stored embedding mismatch')
                score=sum(a*b for a,b in zip(v,struct.unpack('<%sf'%dim,packed)));semantic.append((key,score))
        dense=[key for key,_ in sorted(semantic,key=lambda row:(-row[1],row[0]))]
        if mode=='semantic':order=dense
        elif mode=='keyword':order=lexical_order
        else:
            ranks={}
            for ranking,weight in ((lexical_order,1),(dense,4 if mode=='dense-hybrid' else 1)):
                for i,key in enumerate(ranking,1):ranks[key]=ranks.get(key,0)+weight/(60+i)
            order=sorted(ranks,key=lambda key:(-ranks[key],key))
        return [lookup[key] for key in order[:k]]

    def packet(self,project,rows,budget=6000,compact_provenance=False):
        exact=[dict(r) for r in self.db.execute('SELECT * FROM memory WHERE project=? AND (exact=1 OR kind="constraint") ORDER BY id',(project,))]
        if any(not r['verified'] for r in exact):raise ValueError('Unverified constraint')
        lines=[f"[constraint] {r['body']} ({r['provenance']})" for r in exact]
        if len('\n'.join(lines))>budget:raise ValueError('Exact constraints exceed budget')
        seen=set(r['id'] for r in exact);ids=[]
        valid={r['id']:r for r in self.documents(project)}
        for row in rows:
            key=row['id']
            if key not in valid or key in seen:continue
            r=valid[key];sources=[dict(s) for s in self.db.execute('SELECT provenance,artifact FROM semantic_sources WHERE project=? AND memory_id=? ORDER BY provenance',(project,key))]
            parent=self.db.execute('SELECT body FROM memory WHERE project=? AND id=?',(project,r['parent_id'])).fetchone()
            provenance=','.join(s['provenance'] for s in sources) if compact_provenance else canonical(sources)
            line=f"[{r['kind']} {'verified' if r['verified'] else 'unverified'}] {r['body']} (title: {parent[0] if parent else ''}; sources: {provenance}; id: {key[:12]})"
            if len('\n'.join([*lines,line]))<=budget:lines.append(line);ids.append(key);seen.add(key)
        return '\n'.join(lines),ids
