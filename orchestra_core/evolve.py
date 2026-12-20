"""Evolution of executable algorithms in closed, resource-bounded instruction languages."""
from dataclasses import dataclass
from itertools import combinations,product
import random
import time
from .store import identity


def pareto(rows,metrics):
    return [r for r in rows if not any(all(a<=b for a,b in zip(metrics(s),metrics(r))) and metrics(s)!=metrics(r) for s in rows)]


class SortNetwork:
    name='sort-network-6'
    width=6
    def initial(self): return [[i,i+1] for end in range(self.width-1,0,-1) for i in range(end)]
    def validate(self,code):
        return isinstance(code,list) and 0<=len(code)<=48 and all(isinstance(p,list) and len(p)==2 and all(type(i)==int for i in p) and 0<=p[0]<p[1]<self.width for p in code)
    def execute(self,code,values):
        values=list(values)
        for a,b in code:
            if values[a]>values[b]: values[a],values[b]=values[b],values[a]
        return values
    def evaluate(self,code):
        if not self.validate(code): raise ValueError('Invalid comparator program')
        # Zero-one principle: exhaustive binary vectors prove a fixed comparator network sorts all totally ordered inputs.
        wrong=sum(self.execute(code,row)!=sorted(row) for row in product((0,1),repeat=self.width))
        return {'errors':wrong,'operations':len(code),'complexity':len(code),'proof':'exhaustive zero-one comparator network','verified':wrong==0}
    def mutate(self,code,rng):
        child=[list(p) for p in code]; op=rng.randrange(5); pair=list(rng.choice(list(combinations(range(self.width),2))))
        if op==0 and child: child.pop(rng.randrange(len(child)))
        elif op==1 and len(child)<48: child.insert(rng.randrange(len(child)+1),pair)
        elif op==2 and child: child[rng.randrange(len(child))]=pair
        elif op==3 and len(child)>1:
            i,j=rng.sample(range(len(child)),2); child[i],child[j]=child[j],child[i]
        elif len(child)>1:
            i=rng.randrange(len(child)-1); child[i:i+2]=reversed(child[i:i+2])
        return child
    def crossover(self,a,b,rng):
        i=rng.randrange(len(a)+1); j=rng.randrange(len(b)+1)
        return (a[:i]+b[j:])[:48]
    def behavior(self,code,fitness): return (fitness['errors']//4,len(code)//2)
    def construct(self,check):
        # Bit-parallel beam synthesis explores actual comparator sequences, not configuration knobs.
        rows=list(product((0,1),repeat=self.width)); target=[0]*self.width; initial=[0]*self.width
        for i,row in enumerate(rows):
            for j,bit in enumerate(row): initial[j]|=bit<<i
            for j,bit in enumerate(sorted(row)): target[j]|=bit<<i
        pairs=list(combinations(range(self.width),2)); beam={tuple(initial):[]}
        for _ in range(15):
            check(); candidates={}
            for state,code in beam.items():
                for a,b in pairs:
                    updated=list(state); updated[a]=state[a]&state[b]; updated[b]=state[a]|state[b]; key=tuple(updated)
                    if key==state or key in candidates: continue
                    child=[*code,[a,b]]
                    if key==tuple(target): return child
                    candidates[key]=child
            def score(state):
                difference=sum((a^b).bit_count() for a,b in zip(state,target))
                inversions=sum((state[a]&~state[b]).bit_count() for a,b in pairs)
                return difference,inversions
            beam=dict(sorted(candidates.items(),key=lambda row:score(row[0]))[:256])
        return None
    def render(self,code):
        body=['def evolved(values):','    x = list(values)']
        for a,b in code: body.append(f'    if x[{a}] > x[{b}]: x[{a}], x[{b}] = x[{b}], x[{a}]')
        return '\n'.join([*body,'    return x'])+'\n'


def expr_nodes(tree):
    if isinstance(tree,int) and not isinstance(tree,bool): return 1
    if tree=='x': return 1
    if isinstance(tree,list) and len(tree)==3 and tree[0] in ('+','*','-'):
        return 1+expr_nodes(tree[1])+expr_nodes(tree[2])
    raise ValueError('Invalid arithmetic AST')


def coefficients(tree):
    if type(tree)==int: return [tree]
    if tree=='x': return [0,1]
    op,l,r=tree; a=coefficients(l); b=coefficients(r)
    if op=='*':
        result=[0]*(len(a)+len(b)-1)
        for i,x in enumerate(a):
            for j,y in enumerate(b): result[i+j]+=x*y
    else:
        result=[0]*max(len(a),len(b))
        for i,x in enumerate(a): result[i]+=x
        for i,y in enumerate(b): result[i]+=y if op=='+' else -y
    while len(result)>1 and result[-1]==0: result.pop()
    return result


def eval_expr(tree,x):
    if type(tree)==int: return tree
    if tree=='x': return x
    op,l,r=tree; a,b=eval_expr(l,x),eval_expr(r,x)
    return a+b if op=='+' else a-b if op=='-' else a*b


def paths(tree,prefix=()):
    yield prefix,tree
    if isinstance(tree,list):
        yield from paths(tree[1],prefix+(1,)); yield from paths(tree[2],prefix+(2,))


def replace_at(tree,path,value):
    if not path: return value
    result=list(tree); result[path[0]]=replace_at(result[path[0]],path[1:],value); return result


class Polynomial:
    name='exact-polynomial'
    def initial(self):
        return ['+',['+',['*',3,['*','x','x']],['*',3,'x']],['+',['*',5,['*','x','x']],['*',5,'x']]]
    def validate(self,tree):
        try:
            return expr_nodes(tree)<=63 and all(len(p)<=12 and (type(v)!=int or abs(v)<=10000) for p,v in paths(tree))
        except (ValueError,RecursionError): return False
    def evaluate(self,tree):
        if not self.validate(tree): raise ValueError('Invalid arithmetic AST')
        actual=coefficients(tree); expected=[0,8,8]
        wrong=sum((actual[i] if i<len(actual) else 0)!=(expected[i] if i<len(expected) else 0) for i in range(max(len(actual),len(expected))))
        return {'errors':wrong,'operations':sum(isinstance(v,list) for _,v in paths(tree)), 'complexity':expr_nodes(tree),
                'proof':'exact integer polynomial coefficient identity','verified':wrong==0,'coefficients':actual}
    def local_options(self,tree):
        if not isinstance(tree,list): return [tree]
        op,a,b=tree; options=[tree]
        if op in ('+','*'): options.append([op,b,a])
        if type(a)==int and type(b)==int: options.append(eval_expr(tree,0))
        if op=='+' and isinstance(a,list) and isinstance(b,list) and a[0]==b[0]=='*':
            for i,j in product((1,2),repeat=2):
                if a[i]==b[j]: options.append(['*',a[i],['+',a[3-i],b[3-j]]])
        if op=='+' and isinstance(a,list) and a[0]=='*' and b in a[1:]: options.append(['*',b,['+',a[2] if a[1]==b else a[1],1]])
        if op=='+' and isinstance(b,list) and b[0]=='*' and a in b[1:]: options.append(['*',a,['+',b[2] if b[1]==a else b[1],1]])
        if op in ('+','*') and isinstance(a,list) and a[0]==op: options.append([op,a[1],[op,a[2],b]])
        if op in ('+','*') and isinstance(b,list) and b[0]==op: options.append([op,[op,a,b[1]],b[2]])
        if op=='+' and a==b: options.append(['*',2,a])
        if op=='*' and (a==1 or b==1): options.append(b if a==1 else a)
        if op=='+' and (a==0 or b==0): options.append(b if a==0 else a)
        return options
    def local(self,tree,rng):
        if not isinstance(tree,list): return rng.choice([tree,0,1,2,'x'])
        options=[*self.local_options(tree),tree[1],tree[2]]
        return rng.choice(options)
    def mutate(self,tree,rng):
        path,node=rng.choice(list(paths(tree))); return replace_at(tree,path,self.local(node,rng))
    def crossover(self,a,b,rng):
        path,_=rng.choice(list(paths(a))); _,node=rng.choice(list(paths(b))); return replace_at(a,path,node)
    def behavior(self,code,fitness): return (fitness['errors'],fitness['operations'],code[0] if isinstance(code,list) else 'leaf',len({identity(v) for _,v in paths(code)}))
    def construct(self,check):
        # Enumerate short exact local rewrites as a constructive seed; every proposed tree is validated.
        current=self.initial(); seen=set()
        for _ in range(12):
            check(); candidates=[]
            for path,node in paths(current):
                for replacement in self.local_options(node):
                    candidate=replace_at(current,path,replacement); key=identity(candidate)
                    if key in seen or not self.validate(candidate): continue
                    seen.add(key); fit=self.evaluate(candidate)
                    if fit['verified']: candidates.append((fit['operations'],fit['complexity'],key,candidate))
            if not candidates: break
            next_tree=min(candidates,key=lambda row:row[:3])[3]
            if self.evaluate(next_tree)['operations']>self.evaluate(current)['operations']: break
            current=next_tree
        return current
    def render(self,code):
        def show(node):
            if not isinstance(node,list): return str(node)
            return f'({show(node[1])} {node[0]} {show(node[2])})'
        return 'def evolved(x):\n    return '+show(code)+'\n'


from .expanded_problems import EXPANDED
PROBLEMS={p.name:p for p in (SortNetwork(),Polynomial())}|EXPANDED


def evolve(problem,store,run,check=lambda:None,seed=41,population=24,generations=30):
    rng=random.Random(seed); archive={}; by_id={}; rejected=0; stalled=0; start=time.monotonic()
    prior={r['id']:dict(r) for r in store.db.execute('SELECT * FROM trials WHERE run=? AND problem=?',(run,problem.name))}
    import json
    def evaluate(code,parents,generation):
        nonlocal rejected
        check()
        if not problem.validate(code): rejected+=1; return None
        key=identity([problem.name,code])
        if key in by_id: return by_id[key]
        fit=json.loads(prior[key]['fitness']) if key in prior else problem.evaluate(code)
        key=store.candidate(run,problem.name,code,parents,fit,generation)
        row={'id':key,'code':code,'fitness':fit}; by_id[key]=row
        behavior=problem.behavior(code,fit)
        old=archive.get(behavior)
        if old is None or objective(row)<objective(old): archive[behavior]=row
        return row
    def objective(row):
        f=row['fitness']; return (f['errors'],f['operations'],f['complexity'])
    base=evaluate(problem.initial(),[],0); champion=base; history=[]
    if hasattr(problem,'construct'):
        constructed=problem.construct(check)
        if constructed is not None:
            row=evaluate(constructed,[base['id']],0)
            if row and objective(row)<objective(champion): champion=row
    for gen in range(1,generations+1):
        check(); elites=sorted(archive.values(),key=objective)[:max(2,population//2)]
        for _ in range(population):
            a=rng.choice(elites); parents=[a['id']]
            child=a['code']
            if rng.random()<.3:
                b=rng.choice(elites); child=problem.crossover(child,b['code'],rng); parents.append(b['id'])
            if problem.validate(child): child=problem.mutate(child,rng)
            row=evaluate(child,parents,gen)
            if row and objective(row)<objective(champion): champion=row
        history.append({'generation':gen,'best':objective(champion),'evaluated':len(by_id)})
        stalled=stalled+1 if len(history)>1 and history[-1]['best']==history[-2]['best'] else 0
        if stalled>=12: break
    valid=[r for r in by_id.values() if r['fitness']['verified']]
    elite=pareto(valid,lambda r:(r['fitness']['operations'],r['fitness']['complexity']))
    return {'problem':problem.name,'seed':seed,'baseline':base,'winner':champion,'verified':champion['fitness']['verified'],
            'generated_python':problem.render(champion['code']),'unique_programs':len(by_id),'rejected_malformed':rejected,
            'pareto_ids':[r['id'] for r in elite],'archive_cells':len(archive),'history':history,'seconds':time.monotonic()-start,
            'improvement_operations':base['fitness']['operations']-champion['fitness']['operations']}
