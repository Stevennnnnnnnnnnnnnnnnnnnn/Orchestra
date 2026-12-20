"""Reproducible exact and numerical benchmark tasks with separate splits."""
from dataclasses import dataclass,asdict
from fractions import Fraction
from itertools import product
import math
import random
import time


@dataclass(frozen=True)
class Case:
    id:str
    category:str
    split:str
    prompt:str
    data:dict
    expected:object
    tolerance:float=0


def generate(seed=1729):
    rng=random.Random(seed); result=[]
    def add(category,i,prompt,data,answer,tolerance=0):
        split=('train','validation','heldout')[i//3]
        result.append(Case(f'{category}-{i}',category,split,prompt,data,answer,tolerance))
    for i in range(9):
        a,b=rng.randrange(8,300),rng.randrange(8,120)
        add('arithmetic',i,f'Calculate {a} * {b}.',{'a':a,'b':b},a*b)
        a,b,c=rng.randrange(2,30),rng.randrange(-30,30),rng.randrange(-30,30)
        add('algebra',i,f'Solve {a}*x + ({b}) = {a*c+b}.',{'a':a,'b':b,'rhs':a*c+b},c)
        k=rng.randrange(2,12); a=rng.randrange(1,12)
        add('root',i,f'Find the positive square root of {k*k+a}.',{'n':k*k+a},math.sqrt(k*k+a),1e-8)
        a,b=rng.randrange(1,5),rng.randrange(2,8)
        # integer polynomial integral has exact rational ground truth; use float tolerance for solver.
        answer=float(Fraction(a*b**3,3)+Fraction(b*b,2)+b)
        add('integration',i,f'Integrate {a}*x^2+x+1 from 0 to {b}.',{'a':a,'b':b},answer,1e-8)
        arr=[rng.randrange(-20,21) for _ in range(7)]
        add('statistics',i,f'Compute the mean of {arr}.',{'values':arr},sum(arr)/len(arr),1e-9)
        a,b,c,d=[rng.randrange(-8,9) for _ in range(4)]
        add('linear',i,f'Determinant of [[{a},{b}],[{c},{d}]].',{'matrix':[[a,b],[c,d]]},a*d-b*c)
        clauses=[(rng.randrange(4),rng.randrange(2),rng.randrange(4),rng.randrange(2)) for _ in range(5)]
        expected=sum(all(bits[a]==av or bits[b]==bv for a,av,b,bv in clauses) for bits in product((0,1),repeat=4))
        add('boolean',i,f'Count assignments of four bits satisfying these OR clauses (index,value,index,value): {clauses}.',{'clauses':clauses},expected)
        edges=[(0,1,rng.randrange(1,12)),(1,2,rng.randrange(1,12)),(0,2,rng.randrange(1,20)),(2,3,rng.randrange(1,12)),(1,3,rng.randrange(1,20))]
        distances=[[0 if x==y else 10**6 for y in range(4)] for x in range(4)]
        for u,v,w in edges: distances[u][v]=w
        for k in range(4):
            for u in range(4):
                for v in range(4): distances[u][v]=min(distances[u][v],distances[u][k]+distances[k][v])
        add('graph',i,f'Directed weighted edges {edges}; shortest distance 0 to 3?',{'edges':edges},distances[0][3])
        arr=[rng.randrange(-40,41) for _ in range(8)]
        add('sorting',i,f'Sort ascending: {arr}',{'values':arr},sorted(arr))
    return result


def solve(case):
    d=case.data; cat=case.category
    if cat=='arithmetic': return d['a']*d['b']
    if cat=='algebra': return (d['rhs']-d['b'])//d['a']
    if cat=='root':
        low,high=0.0,float(d['n'])
        for _ in range(90):
            mid=(low+high)/2
            if mid*mid<d['n']: low=mid
            else: high=mid
        return (low+high)/2
    if cat=='integration':
        # Simpson is exact on a quadratic, independent from the analytic ground truth.
        b=d['b']; f=lambda x:d['a']*x*x+x+1
        return b*(f(0)+4*f(b/2)+f(b))/6
    if cat=='statistics': return float(sum(map(Fraction,d['values']))/len(d['values']))
    if cat=='linear':
        a,b=d['matrix']; return a[0]*b[1]-a[1]*b[0]
    if cat=='boolean':
        count=0
        for mask in range(16):
            if all(((mask>>a)&1)==av or ((mask>>b)&1)==bv for a,av,b,bv in d['clauses']): count+=1
        return count
    if cat=='graph':
        import heapq
        queue=[(0,0)]; visited=set()
        while queue:
            distance,u=heapq.heappop(queue)
            if u==3: return distance
            if u in visited: continue
            visited.add(u)
            for a,b,w in d['edges']:
                if a==u and b not in visited: heapq.heappush(queue,(distance+w,b))
        raise ValueError('No path')
    if cat=='sorting':
        result=[]
        for value in d['values']:
            i=len(result)
            while i and result[i-1]>value: i-=1
            result.insert(i,value)
        return result
    raise ValueError('Unknown problem category')


def correct(case,value):
    if isinstance(case.expected,list): return isinstance(value,list) and all(type(v)==int for v in value) and value==case.expected
    if type(value) not in (int,float) or not math.isfinite(value): return False
    return abs(value-case.expected)<=case.tolerance


def deterministic_report(seed=1729,check=lambda:None):
    start=time.monotonic(); rows=[]
    for case in generate(seed):
        check(); a=solve(case); rows.append({'case':asdict(case),'answer':a,'verified':correct(case,a)})
    return {'seed':seed,'cases':rows,'correct':sum(r['verified'] for r in rows),'total':len(rows),'seconds':time.monotonic()-start,
            'model_calls':0,'spending_usd':0}


def registry():
    from .controller import Registry
    r=Registry()
    r.register('deterministic-benchmark',lambda inputs,_,check:deterministic_report(inputs.get('seed',1729),check),
               lambda inputs,_,out:out['total']==81 and all(row['verified'] for row in out['cases']))
    return r
