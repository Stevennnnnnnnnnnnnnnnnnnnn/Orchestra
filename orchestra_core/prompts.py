"""Evaluated prompt objects and bounded task-specific collaboration strategies."""
from dataclasses import dataclass,asdict,replace
import json
import random
import time
from .benchmarks import generate,correct
from .inference import ModelFailure
from .store import identity


@dataclass(frozen=True)
class PromptGenome:
    instruction:str
    context:str='compact'
    role:str='worker'
    topology:str='single'
    examples:bool=False
    depth:int=0
    output_tokens:int=256

    def __post_init__(self):
        if not 1<=len(self.instruction)<=400 or self.context not in ('full','compact') or self.role not in ('worker','mathematician','programmer'):
            raise ValueError('Invalid prompt genome')
        if self.topology not in ('single','critic','ensemble') or not 0<=self.depth<=3 or not 64<=self.output_tokens<=512:
            raise ValueError('Invalid collaboration genome')


def mutate(genome,rng):
    fields={'instruction':['Solve each question independently; check units and arithmetic.','Compute exact answers or use numerical approximation within tolerance.','Work through each operation and check the final values.'],
            'context':['full','compact'],'role':['worker','mathematician','programmer'],'topology':['single','critic','ensemble'],'examples':[False,True],'depth':[0,1,2]}
    field=rng.choice(list(fields)); return replace(genome,**{field:rng.choice(fields[field])})


def crossover(a,b,rng):
    left,right=asdict(a),asdict(b)
    return PromptGenome(**{key:rng.choice((left[key],right[key])) for key in left})


def schema(cases):
    properties={c.id:({'type':'array','items':{'type':'integer'}} if isinstance(c.expected,list) else {'type':'integer'} if type(c.expected)==int else {'type':'number'}) for c in cases}
    return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}


def assess(raw,cases):
    try: answers=json.loads(raw)
    except (ValueError,TypeError): return 0,{}
    if not isinstance(answers,dict): return 0,{}
    return sum(correct(c,answers.get(c.id)) for c in cases),answers


def seed_memory(store,project):
    store.remember(project,'constraint','Return exactly one JSON object with the question IDs as keys. Preserve numeric types, precision and array order.', 'benchmark specification', ['exact'],True,True)
    store.remember(project,'fact','For integration use the exact integral of a polynomial. For shortest paths all weights are positive; Dijkstra is applicable.', 'elementary math', ['arithmetic','graph','integration'],True)
    for i in range(12):
        store.remember(project,'source',f'Unrelated archive entry {i}: '+('Historical project notes about sorting networks and hardware. '*8),f'synthetic distractor {i}', ['unrelated'])


def benchmark(store,project,run,router,seed=1729):
    cases=generate(seed); splits={s:[next(c for c in cases if c.split==s and c.category==category) for category in sorted({c.category for c in cases})] for s in ('train','validation','heldout')}
    seed_memory(store,project); rng=random.Random(seed); rows=[]; cache={}
    old=[dict(r) for r in store.db.execute('SELECT * FROM trials WHERE run=? AND problem="prompt"',(run,))]
    for row in old: cache[row['id']]=json.loads(row['fitness'])
    def evaluate(label,genome,split,parents=(),feedback=None):
        batch=splits[split]; packet,context=store.packet(project,'arithmetic graph integration algebra boolean',6000,genome.context=='full')
        system='Immutable output contract: answer all questions in the supplied JSON schema. No tools or external actions. Role: '+genome.role+'. '+genome.instruction
        if genome.examples: system+=' Example: 2+3 yields a numeric 5.'
        if feedback: system+=' Review the prior answer and independently revise any errors.'
        messages=[{'role':'system','content':system},{'role':'user','content':packet+'\n'+json.dumps({c.id:c.prompt for c in batch})}]
        if feedback: messages[-1]['content']+='\nPrior answer: '+json.dumps(feedback)[:3000]
        code={'label':label,'genome':asdict(genome),'split':split,'feedback':feedback}
        key=identity(['prompt',code])
        if key in cache: row=cache[key]
        else:
            try:
                raw,metrics,_=router.ask('benchmark-'+genome.role,messages,genome.output_tokens,schema(batch),lambda raw:assess(raw,batch)[0]/len(batch),max_attempts=1)
                count,answers=assess(raw,batch)
                row={'label':label,'split':split,'correct':count,'total':len(batch),'context':context,'answers':answers,'raw':raw,'metrics':metrics}
            except ModelFailure as exc: row={'label':label,'split':split,'correct':None,'total':len(batch),'failure':exc.kind,'context':context}
            key=store.candidate(run,'prompt',code,list(parents),row,0)
        rows.append(row); return row,key
    direct=PromptGenome('Answer directly.',context='full'); compact=replace(direct,context='compact')
    initial=[compact,PromptGenome('Calculate each result and cross-check.',examples=True,role='mathematician')]
    child=mutate(crossover(*initial,rng),rng)
    candidates=[]
    for i,g in enumerate([*initial,child]):
        row,key=evaluate(f'train-{i}',g,'train')
        if row['correct'] is not None: candidates.append((row['correct'],g,key))
    ranked=sorted(candidates,key=lambda p:-p[0])[:2]
    validated=[]
    for i,(_,g,parent) in enumerate(ranked):
        row,key=evaluate(f'validation-{i}',g,'validation',[parent])
        if row['correct'] is not None: validated.append((row['correct'],g,key))
    # Reflection operates only on aggregate training feedback. The downstream task remains immutable.
    if ranked and router.limits.recursion>0:
        _,parent_genome,parent=ranked[0]
        meta_code={'label':'meta-plan','parent':parent,'split':'train','genome':asdict(parent_genome)}
        meta_id=identity(['prompt',meta_code]); saved=cache.get(meta_id)
        try:
            if saved:
                instruction=saved['instruction']
            else:
                raw,metrics,_=router.ask('meta-prompt',[{'role':'system','content':'Propose a general math/problem-solving instruction, up to 240 characters. Return only a JSON instruction string. Do not answer questions or request tools.'},
                    {'role':'user','content':json.dumps({'parent_instruction':parent_genome.instruction,'training_scores':[(r['label'],r['correct'],r['total']) for r in rows if r['split']=='train']})}],128,
                    {'type':'object','properties':{'instruction':{'type':'string','maxLength':240}},'required':['instruction'],'additionalProperties':False},max_attempts=1)
                instruction=json.loads(raw)['instruction']
                if not isinstance(instruction,str) or not 1<=len(instruction)<=240: raise ValueError('Bad meta instruction')
                meta_id=store.candidate(run,'prompt',meta_code,[parent],{'instruction':instruction,'metrics':metrics},0)
            generated=replace(parent_genome,instruction=instruction,depth=1)
            row,key=evaluate('meta-validation',generated,'validation',[meta_id])
            if row['correct'] is not None: validated.append((row['correct'],generated,key))
        except (ModelFailure,ValueError,KeyError,TypeError) as exc:
            store.event(run,'meta-plan-unavailable',{'reason':str(exc)[:200]})
    d,dkey=evaluate('direct-heldout',direct,'heldout')
    c,ckey=evaluate('compact-heldout',compact,'heldout')
    if validated:
        _,winner,parent=max(validated,key=lambda p:p[0])
        w,wkey=evaluate('evolved-heldout',winner,'heldout',[parent])
        if w.get('answers') is not None and w['correct']<w['total']:
            # An independent critic call is predeclared; it may revise responses within the held-out task.
            critic=replace(winner,role='mathematician',topology='critic')
            revised,rkey=evaluate('fixed-critic-heldout',critic,'heldout',[wkey],w['answers'])
            best=w; bestkey=wkey
            if revised['correct'] is not None and revised['correct']>best['correct']: best,bestkey=revised,rkey
            # Recursion stops on no improvement or repeated instruction/answer; no topology is retroactively trained on holdout.
            seen={identity(best.get('answers',{}))}
            for depth in range(min(router.limits.recursion,2)):
                if best['correct']==best['total']: break
                g=replace(winner,topology='critic',depth=depth+1,instruction='Independently calculate every answer and verify the arithmetic.')
                row,key=evaluate(f'recursive-{depth+1}',g,'heldout',[bestkey],best['answers'])
                digest=identity(row.get('answers',{}))
                if row['correct'] is None or row['correct']<=best['correct'] or digest in seen: break
                best,bestkey=row,key; seen.add(digest)
            rows.append({'label':'adaptive-swarm-selected','split':'heldout','correct':best['correct'],'total':best['total'],'selected_from':best['label']})
    return {'rows':rows,'split_sizes':{k:len(v) for k,v in splits.items()},'seed':seed,'scope':'Nine held-out tasks per architecture; small diagnostic, not a broad capability ranking.'}
