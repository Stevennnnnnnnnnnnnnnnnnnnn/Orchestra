"""Local model inventory, persistent routing feedback, and finite residency."""
from dataclasses import dataclass, asdict
import json
import math
import sqlite3
import time
import urllib.request
import urllib.error
from urllib.parse import urlsplit

from .resources import Limits, snapshot, placement, cpu_times, cpu_percent


class ModelFailure(RuntimeError):
    def __init__(self, kind, retryable=False, cooldown=0):
        super().__init__(kind); self.kind=kind; self.retryable=retryable; self.cooldown=cooldown


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None


class OllamaRuntime:
    def __init__(self,endpoint='http://127.0.0.1:11434',timeout=60):
        url=urlsplit(endpoint)
        if url.scheme!='http' or url.hostname not in {'localhost','127.0.0.1','::1'} or url.username or url.password or url.query or url.fragment or url.path not in ('','/'):
            raise ValueError('Local Ollama loopback endpoint required')
        self.endpoint=endpoint.rstrip('/'); self.timeout=timeout
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())

    def request(self,path,body=None,timeout=None):
        request=urllib.request.Request(self.endpoint+path, data=json.dumps(body).encode() if body is not None else None,
            headers={'Content-Type':'application/json','Accept':'application/json'})
        try:
            with self.opener.open(request,timeout=max(1,min(self.timeout,timeout or self.timeout))) as response:
                data=response.read(2_000_001)
                if len(data)>2_000_000: raise ModelFailure('response_size')
                return json.loads(data)
        except urllib.error.HTTPError as exc:
            if exc.code in (429,502,503,504):
                try: delay=int(exc.headers.get('Retry-After','15'))
                except ValueError: delay=15
                raise ModelFailure('http_'+str(exc.code),True,max(5,min(3600,delay))) from exc
            raise ModelFailure('http_'+str(exc.code)) from exc
        except (TimeoutError,OSError,urllib.error.URLError) as exc:
            raise ModelFailure('timeout' if isinstance(exc,TimeoutError) else 'unavailable',True,10) from exc
        except (ValueError,TypeError) as exc: raise ModelFailure('invalid_response') from exc

    def running(self): return self.request('/api/ps',timeout=5).get('models',[])

    def discover(self):
        rows=[]
        for tag in self.request('/api/tags',timeout=5).get('models',[]):
            name=tag['name']; size=int(tag.get('size',0)); remote=bool(tag.get('remote_host')) or 'cloud' in name.lower()
            if remote: continue
            try: details=self.request('/api/show',{'model':name},timeout=8)
            except ModelFailure: details={}
            info=details.get('model_info',{}); meta=details.get('details',{})
            def suffix(key): return next((v for k,v in info.items() if k.endswith('.'+key) and type(v)==int),None)
            blocks=suffix('block_count'); kvheads=suffix('attention.head_count_kv'); dim=suffix('attention.key_length')
            if dim is None:
                embed=suffix('embedding_length'); heads=suffix('attention.head_count')
                dim=embed//heads if embed and heads else None
            kv=4*blocks*kvheads*dim if blocks and kvheads and dim else None
            caps=tuple(details.get('capabilities',[]))
            rows.append(Model(name,tag.get('digest',''),size,suffix('context_length') or 0,caps,
                              meta.get('quantization_level'),info.get('general.parameter_count'),suffix('expert_used_count'),suffix('expert_count'),kv,
                              info.get('general.active_parameter_count')))
        return rows

    def chat(self,model,messages,context,output,keep_alive,timeout,schema=None):
        body={'model':model,'messages':messages,'stream':False,'keep_alive':keep_alive,
              'format':schema or 'json','options':{'num_ctx':context,'num_predict':output,'temperature':0}}
        return self.request('/api/chat',body,timeout)

    def warm(self,model,context,keep_alive,timeout=60):
        return self.request('/api/generate',{'model':model,'prompt':'','stream':False,'keep_alive':keep_alive,'options':{'num_ctx':context}},timeout)

    def unload(self,model): return self.request('/api/generate',{'model':model,'prompt':'','stream':False,'keep_alive':0},timeout=10)


@dataclass(frozen=True)
class Model:
    name:str
    digest:str
    weight_bytes:int
    context:int
    capabilities:tuple
    quantization:str|None=None
    total_parameters:int|None=None
    active_experts:int|None=None
    total_experts:int|None=None
    kv_per_token:int|None=None
    active_parameters:int|None=None


class ModelHistory:
    def __init__(self,db):
        self.db=db
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS model_feedback(id INTEGER PRIMARY KEY, at REAL, category TEXT, model TEXT,
          digest TEXT, success INTEGER, reward REAL, seconds REAL, input_tokens INTEGER, output_tokens INTEGER,
          failure TEXT, metrics TEXT);
        CREATE TABLE IF NOT EXISTS model_breakers(model TEXT PRIMARY KEY, failures INTEGER, until_epoch REAL);
        CREATE TABLE IF NOT EXISTS run_budget(run_id TEXT PRIMARY KEY,calls INTEGER DEFAULT 0,input_chars INTEGER DEFAULT 0,output_tokens INTEGER DEFAULT 0);
        ''')

    def reserve(self,run,limits,chars,tokens):
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO run_budget(run_id) VALUES(?)',(run,))
            row=self.db.execute('UPDATE run_budget SET calls=calls+1,input_chars=input_chars+?,output_tokens=output_tokens+? WHERE run_id=? AND calls<? AND input_chars+?<=? AND output_tokens+?<=?',
                (chars,tokens,run,limits.model_calls,chars,limits.input_chars,tokens,limits.output_tokens))
            return row.rowcount==1

    def stats(self,category,model):
        row=self.db.execute('SELECT count(*),avg(reward),avg(seconds),sum(success) FROM model_feedback WHERE category=? AND digest=? AND model=?',(category,model.digest,model.name)).fetchone()
        if not row[0] and category.startswith('collective-'):
            role=category.removeprefix('collective-');alias={'solver':'math','mathematician':'math','programmer':'programming','planner':'planning','critic':'critique'}.get(role)
            if alias:row=self.db.execute('SELECT count(*),avg(reward),avg(seconds),sum(success) FROM model_feedback WHERE category=? AND digest=? AND model=?',('capability-'+alias,model.digest,model.name)).fetchone()
        return {'n':row[0],'reward':row[1] or 0,'seconds':row[2] or 0,'successes':row[3] or 0}

    def latency(self,model,resident):
        rows=self.db.execute('SELECT seconds,metrics FROM model_feedback WHERE model=? AND digest=? AND failure IS NULL ORDER BY id DESC LIMIT 30',(model.name,model.digest)).fetchall()
        if not rows: return max(1,model.weight_bytes/1024**3) if resident else max(3,model.weight_bytes/1024**3*2)
        values=[(r[0],json.loads(r[1]).get('load_seconds',0)) for r in rows]
        compute=sum(max(.05,total-load) for total,load in values)/len(values)
        cold=[load for _,load in values if load>.5]
        return compute+(0 if resident else sum(cold)/len(cold) if cold else max(1,model.weight_bytes/1024**3))

    def feedback(self,category,model,reward,seconds,metrics,failure=None):
        with self.db:
            self.db.execute('INSERT INTO model_feedback(at,category,model,digest,success,reward,seconds,input_tokens,output_tokens,failure,metrics) VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                (time.time(),category,model.name,model.digest,int(reward==1 and not failure),reward,seconds,metrics.get('input_tokens'),metrics.get('output_tokens'),failure,json.dumps(metrics)))
            if failure:
                previous=self.db.execute('SELECT failures FROM model_breakers WHERE model=?',(model.name,)).fetchone()
                count=(previous[0] if previous else 0)+1
                delay=min(300,5*2**min(count-1,6))
                delay=max(delay,int(metrics.get('cooldown',0)))
                self.db.execute('INSERT OR REPLACE INTO model_breakers VALUES(?,?,?)',(model.name,count,time.time()+delay))
            else: self.db.execute('DELETE FROM model_breakers WHERE model=?',(model.name,))

    def blocked(self,model):
        row=self.db.execute('SELECT until_epoch FROM model_breakers WHERE model=?',(model.name,)).fetchone()
        return bool(row and row[0]>time.time())


def rank(rows,history,category,strategy,preferred=None):
    total=sum(history.stats(category,m)['n'] for m,_ in rows)+1
    def key(item):
        m,p=item; s=history.stats(category,m); size=m.weight_bytes; resident=p['resident']
        if strategy=='fixed': return (m.name!=preferred,size,m.name)
        if strategy=='smallest': return (size,not resident,m.name)
        if strategy=='fastest': return (s['seconds'] if s['n'] else 1e6,not resident,size,m.name)
        if strategy=='accuracy': return (-s['reward'] if s['n'] else 0,not resident,size,m.name)
        if strategy=='historical': return (-(s['reward']/max(.1,s['seconds'])) if s['n'] else 0,not resident,size,m.name)
        if strategy=='bandit': return (-(s['reward']+math.sqrt(2*math.log(total+1)/max(1,s['n']))),not resident,size,m.name)
        if strategy=='cost-bandit':
            optimistic=min(1,s['reward']+math.sqrt(math.log(total+1)/max(1,s['n'])))
            return (-optimistic/max(.1,history.latency(m,resident)),not resident,size,m.name)
        if strategy=='resource': return (p['placement_estimate']!='gpu',not resident,p['estimated_host_bytes'],size,m.name)
        raise ValueError('Unknown routing strategy')
    return sorted(rows,key=key)


class Router:
    def __init__(self,runtime,history,run_id,limits=Limits(),strategy='resource',preferred=None,host=snapshot,allowed=None,stop=lambda:False):
        self.runtime=runtime; self.history=history; self.run_id=run_id; self.limits=limits
        self.strategy=strategy; self.preferred=preferred; self.host=host; self.allowed=set(allowed) if allowed else None
        self.stop=stop; self.deadline=time.monotonic()+limits.seconds; self.models=runtime.discover(); self.initial={m.get('name',m.get('model')) for m in runtime.running()}; self.owned=set()

    def close(self):
        for name in tuple(self.owned):
            try: self.runtime.unload(name)
            except ModelFailure: pass
        self.owned.clear()

    def __enter__(self): return self
    def __exit__(self,*args): self.close()

    def eligible(self,needed):
        host=self.host(); loaded=self.runtime.running()
        if host['disk_free_bytes']<self.limits.disk_reserve: raise ModelFailure('disk_headroom')
        if host.get('ram_available_bytes',0) is not None and host.get('ram_available_bytes',0)<self.limits.ram_reserve:
            self.close(); raise ModelFailure('ram_headroom')
        return [(m,placement(m,host,loaded,self.limits,needed)) for m in self.models if (self.allowed is None or m.name in self.allowed)]

    def ask(self,category,messages,output=128,schema=None,verify=None,max_attempts=3,model_name=None,routing_strategy=None,exclude_models=()):
        if self.stop(): raise ModelFailure('paused')
        if not 1<=output<=4096 or not 1<=max_attempts<=10: raise ValueError('Request budget')
        chars=sum(len(m['content']) for m in messages)
        # UTF-8 bytes / 2 is a conservative planning heuristic, actual tokens come from the runtime.
        needed=sum(len(m['content'].encode()) for m in messages)//2+output+128
        rows=[(m,p) for m,p in self.eligible(needed) if p['eligible'] and not self.history.blocked(m) and m.name not in exclude_models and (model_name is None or m.name==model_name)]
        attempts=[]
        for model,plan in rank(rows,self.history,category,routing_strategy or self.strategy,self.preferred)[:max_attempts]:
            if self.stop() or time.monotonic()>=self.deadline: break
            # Unload only models loaded by this controller before switching.
            for name in self.owned-{model.name}:
                try: self.runtime.unload(name)
                except ModelFailure: continue
                self.owned.remove(name)
            if not self.history.reserve(self.run_id,self.limits,chars,output): raise ModelFailure('run_budget')
            if model.name not in self.initial: self.owned.add(model.name)
            start=time.monotonic(); cpu=cpu_times()
            try:
                reply=self.runtime.chat(model.name,messages,plan['context'],output,self.limits.residency_seconds,max(1,self.deadline-time.monotonic()),schema)
                raw=reply['message']['content']; seconds=time.monotonic()-start
                loaded=next((m for m in self.runtime.running() if m.get('name',m.get('model'))==model.name),{})
                total=loaded.get('size'); vram=loaded.get('size_vram')
                metrics={'model':model.name,'digest':model.digest,'seconds':seconds,'input_tokens':reply.get('prompt_eval_count'),
                         'output_tokens':reply.get('eval_count'),'load_seconds':reply.get('load_duration',0)/1e9,
                         'prompt_seconds':reply.get('prompt_eval_duration',0)/1e9,'generation_seconds':reply.get('eval_duration',0)/1e9,
                         'resident_total_bytes':total,'resident_vram_bytes':vram,'resident_cpu_bytes':total-vram if total is not None and vram is not None else None,
                         'placement':'gpu' if total and vram==total else 'hybrid' if vram else 'cpu' if total else 'unknown',
                         'gpu_utilization':None,'host_cpu_percent':cpu_percent(cpu,cpu_times()),'plan':plan}
                if loaded and metrics['placement'] in ('cpu','hybrid') and not self.limits.allow_cpu_offload:
                    if model.name in self.owned:
                        self.runtime.unload(model.name); self.owned.discard(model.name)
                    raise ModelFailure('unexpected_cpu_offload')
                reward=float(verify(raw)) if verify else 0.0
                if not 0<=reward<=1: raise ValueError('Verifier reward out of range')
                metrics['reward']=reward
                self.history.feedback(category,model,reward,seconds,metrics)
                attempts.append({'model':model.name,'reward':reward,'input_tokens':metrics['input_tokens'],'output_tokens':metrics['output_tokens'],'seconds':seconds})
                if verify is None or reward==1 or len(rows)==1: return raw,metrics,attempts
                # A partially correct response remains evidence; return best if all attempts fail.
                if 'best' not in locals() or reward>best[1]['reward']: best=(raw,metrics,attempts)
            except ModelFailure as exc:
                self.history.feedback(category,model,0,time.monotonic()-start,{'cooldown':exc.cooldown},exc.kind)
                attempts.append({'model':model.name,'failure':exc.kind})
                if exc.retryable and time.monotonic()+.25<self.deadline: time.sleep(.25)
            except (KeyError,TypeError,ValueError) as exc:
                self.history.feedback(category,model,0,time.monotonic()-start,{},'malformed_response')
                attempts.append({'model':model.name,'failure':'malformed_response'})
        if 'best' in locals(): return best
        raise ModelFailure('no_compatible_worker')
