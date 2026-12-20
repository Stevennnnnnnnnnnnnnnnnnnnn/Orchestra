"""Additional bounded executable algorithm representations and independent evaluators."""
from fractions import Fraction
from itertools import product,combinations
import math,random
from .safe_program import validate,execute,render,Policy


def paths(tree,prefix=()):
    yield prefix,tree
    if isinstance(tree,list):
        for i in range(1,len(tree)):yield from paths(tree[i],prefix+(i,))


def replace_at(tree,path,value):
    if not path:return value
    result=list(tree);result[path[0]]=replace_at(result[path[0]],path[1:],value);return result


class BooleanSynthesis:
    name='boolean-majority-parity';variables=('a','b','c','d');policy=Policy(max_nodes=127,max_steps=127,max_depth=16)
    @staticmethod
    def target(bits):return int((sum(bits[:3])>=2)^bool(bits[3]))
    def initial(self):
        terms=[]
        for bits in product((0,1),repeat=4):
            if not self.target(bits):continue
            leaves=[v if bit else ['not',v] for v,bit in zip(self.variables,bits)]
            term=leaves[0]
            for leaf in leaves[1:]:term=['and',term,leaf]
            terms.append(term)
        tree=terms[0]
        for term in terms[1:]:tree=['or',tree,term]
        return tree
    def validate(self,code):
        try:
            validate(code,self.variables,self.policy)
            return all(type(node)==str or type(node)==int and node in (0,1) or type(node)==list and node[0] in ('and','or','xor','not') for _,node in paths(code))
        except (ValueError,TypeError,RecursionError):return False
    def evaluate(self,code):
        if not self.validate(code):raise ValueError('Invalid Boolean AST')
        errors=sum(execute(code,dict(zip(self.variables,bits)),self.policy)!=self.target(bits) for bits in product((0,1),repeat=4));ops=sum(isinstance(node,list) for _,node in paths(code))
        return {'errors':errors,'operations':ops,'complexity':validate(code,self.variables,self.policy),'verified':errors==0,'proof':'all 16 input assignments'}
    def construct(self,check):
        # Exact truth-table dynamic programming up to five operators; known functions may be rediscovered.
        rows=list(product((0,1),repeat=4));goal=sum(self.target(b)<<i for i,b in enumerate(rows));mask=(1<<16)-1
        levels=[{0:0,mask:1,**{sum(b[j]<<i for i,b in enumerate(rows)):v for j,v in enumerate(self.variables)}}];seen=set(levels[0]);
        for cost in range(1,6):
            check();current={}
            for a,node in levels[cost-1].items():
                if a^mask not in seen:current[a^mask]=['not',node]
            for left in range(cost):
                right=cost-1-left
                if left>right:continue
                for a,ta in levels[left].items():
                    for b,tb in levels[right].items():
                        for kind,value in [('and',a&b),('or',a|b),('xor',a^b)]:
                            if value not in seen and value not in current:current[value]=[kind,ta,tb]
                            if value==goal:return current.get(goal) or next((level[goal] for level in levels if goal in level),None)
            levels.append(current);seen.update(current)
        return None
    def mutate(self,code,rng):
        p,node=rng.choice(list(paths(code)));replacement=rng.choice([0,1,*self.variables,node,['not',node]])
        if isinstance(node,list) and len(node)==3:replacement=rng.choice([replacement,node[1],node[2],[rng.choice(('and','or','xor')),node[1],node[2]]])
        return replace_at(code,p,replacement)
    def crossover(self,a,b,rng):return replace_at(a,rng.choice(list(paths(a)))[0],rng.choice(list(paths(b)))[1])
    def behavior(self,code,fit):return (fit['errors'],fit['operations'],code[0] if isinstance(code,list) else 'leaf')
    def render(self,code):return render(code,self.variables)


# Elements a+b sqrt(3); exact rational moments establish quadrature equivalence.
NODES=((Fraction(0),Fraction(0)),(Fraction(1,2),Fraction(0)),(Fraction(1),Fraction(0)),(Fraction(1,2),Fraction(-1,6)),(Fraction(1,2),Fraction(1,6)))
def mul(a,b):return a[0]*b[0]+3*a[1]*b[1],a[0]*b[1]+a[1]*b[0]
def moment(node,k):
    value=(Fraction(1),Fraction(0))
    for _ in range(k):value=mul(value,NODES[node])
    return value


class Quadrature:
    name='cubic-quadrature';
    def initial(self):return [[0,1],[1,4],[2,1]]
    def validate(self,code):return isinstance(code,list) and 1<=len(code)<=5 and all(isinstance(t,list) and len(t)==2 and type(t[0])==type(t[1])==int and 0<=t[0]<5 and -12<=t[1]<=12 and t[1]!=0 for t in code) and len({t[0] for t in code})==len(code)
    def evaluate(self,code):
        if not self.validate(code):raise ValueError('Invalid quadrature instruction')
        errors=0
        for degree in range(4):
            parts=[(Fraction(w,6)*moment(n,degree)[0],Fraction(w,6)*moment(n,degree)[1]) for n,w in code]
            errors+= (sum(a for a,b in parts),sum(b for a,b in parts))!=(Fraction(1,degree+1),0)
        return {'errors':errors,'operations':len(code),'complexity':len(code),'verified':errors==0,'proof':'exact moments k=0..3 in Q(sqrt(3))'}
    def execute(self,code,f):return sum(w/6*f(float(NODES[n][0])+float(NODES[n][1])*math.sqrt(3)) for n,w in code)
    def construct(self,check):
        for count in (1,2,3):
            for nodes in combinations(range(5),count):
                for weights in product(range(1,7),repeat=count):
                    check();candidate=[[n,w] for n,w in zip(nodes,weights)]
                    if self.evaluate(candidate)['verified']:return candidate
    def mutate(self,code,rng):
        child=[list(t) for t in code];i=rng.randrange(len(child));op=rng.randrange(3)
        if op==0:child[i][1]+=rng.choice((-1,1))
        elif op==1:child[i][0]=rng.randrange(5)
        elif len(child)>1:child.pop(i)
        return child
    def crossover(self,a,b,rng):return a[:rng.randrange(len(a)+1)]+b[rng.randrange(len(b)):]
    def behavior(self,code,fit):return (fit['errors'],fit['operations'],tuple(sorted(n for n,w in code)))
    def render(self,code):return 'def evolved(f):\n    import math\n    return '+' + '.join(f'({w}/6)*f({float(NODES[n][0])!r} + ({float(NODES[n][1])!r})*math.sqrt(3))' for n,w in code)+'\n'


class RootFinder:
    name='square-root-method'
    def initial(self):return {'initial':'upper','steps':['bisect']}
    def validate(self,code):return isinstance(code,dict) and set(code)=={'initial','steps'} and code['initial'] in ('upper','scaled','unit') and isinstance(code['steps'],list) and 1<=len(code['steps'])<=4 and all(s in ('bisect','newton') for s in code['steps'])
    def execute(self,code,n):
        low=0.;high=max(1.,n);x=high if code['initial']=='upper' else 1. if code['initial']=='unit' else math.ldexp(1.,math.frexp(n)[1]//2)
        for i in range(1,81):
            if abs(x*x-n)<=n*1e-12:return x,i
            if x*x<n:low=max(low,x)
            else:high=min(high,x)
            candidate=(x+n/x)/2 if code['steps'][(i-1)%len(code['steps'])]=='newton' else (low+high)/2
            x=candidate if low<candidate<=high else (low+high)/2
        return x,80
    def evaluate(self,code):
        if not self.validate(code):raise ValueError('Invalid root program')
        rng=random.Random(2905);samples=[1e-6,1e6,1.,2.,4.,10.]+[10**rng.uniform(-6,6) for _ in range(64)];errors=0;steps=0
        for n in samples:
            x,count=self.execute(code,n);errors+=abs(x-math.sqrt(n))>1e-10*math.sqrt(n);steps+=count
        return {'errors':errors,'operations':steps,'complexity':len(code['steps']),'verified':errors==0,'proof':'bounded numerical screening, 70 fixed positive inputs, relative error <= 1e-10'}
    def construct(self,check):check();return {'initial':'scaled','steps':['newton']}
    def mutate(self,code,rng):
        child={'initial':code['initial'],'steps':list(code['steps'])}
        if rng.random()<.5:child['initial']=rng.choice(('upper','scaled','unit'))
        elif len(child['steps'])<4 and rng.random()<.5:child['steps'].append(rng.choice(('bisect','newton')))
        else:child['steps'][rng.randrange(len(child['steps']))]=rng.choice(('bisect','newton'))
        return child
    def crossover(self,a,b,rng):return {'initial':rng.choice((a['initial'],b['initial'])),'steps':(a['steps'][:1]+b['steps'][:3])}
    def behavior(self,code,fit):return (fit['errors'],code['initial'],tuple(code['steps']))
    def render(self,code):
        return f'''def evolved(n):
    import math
    if not 1e-6 <= n <= 1e6: raise ValueError('reviewed domain')
    low, high = 0., max(1., n)
    mode, steps = {code['initial']!r}, {code['steps']!r}
    x = high if mode == 'upper' else 1. if mode == 'unit' else math.ldexp(1., math.frexp(n)[1]//2)
    for i in range(1, 81):
        if abs(x*x-n) <= n*1e-12: break
        if x*x<n: low=max(low,x)
        else: high=min(high,x)
        candidate=(x+n/x)/2 if steps[(i-1)%len(steps)]=='newton' else (low+high)/2
        x=candidate if low<candidate<=high else (low+high)/2
    return x
'''


class MatrixChain:
    name='matrix-chain-order';dims=(5,60,10,70,5)
    def initial(self):return [[[0,1],2],3]
    def trees(self,start,end):
        if start==end:return [start]
        return [[a,b] for k in range(start,end) for a in self.trees(start,k) for b in self.trees(k+1,end)]
    def validate(self,code):
        def leaves(t,depth=0):
            if depth>4:raise ValueError('tree depth')
            if type(t)==int:return [t]
            if not isinstance(t,list) or len(t)!=2:raise ValueError('tree shape')
            return leaves(t[0],depth+1)+leaves(t[1],depth+1)
        try:return leaves(code)==list(range(4))
        except ValueError:return False
    def cost(self,tree):
        if type(tree)==int:return self.dims[tree],self.dims[tree+1],0
        a,b,c=self.cost(tree[0]);d,e,f=self.cost(tree[1]);assert b==d;return a,e,c+f+a*b*e
    def evaluate(self,code):
        if not self.validate(code):raise ValueError('Matrix chain shape')
        return {'errors':0,'operations':self.cost(code)[2],'complexity':3,'verified':True,'proof':'ordered exact integer matrix products, associativity and compatible shapes'}
    def construct(self,check):check();return min(self.trees(0,3),key=lambda t:self.cost(t)[2])
    def mutate(self,code,rng):return rng.choice(self.trees(0,3))
    def crossover(self,a,b,rng):return rng.choice((a,b))
    def behavior(self,code,fit):return (fit['operations'],str(code))
    def execute(self,tree,matrices):
        if type(tree)==int:return matrices[tree]
        a=self.execute(tree[0],matrices);b=self.execute(tree[1],matrices);return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]
    def render(self,code):
        def show(t):return f'm[{t}]' if type(t)==int else f'mul({show(t[0])}, {show(t[1])})'
        return 'def evolved(m):\n    def mul(a,b):\n        return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]\n    return '+show(code)+'\n'


class GraphRelaxation:
    name='dag-relaxation-order';edges=((3,4),(2,4),(1,3),(0,2),(1,2),(0,1),(2,3))
    def initial(self):return {'order':list(range(len(self.edges))),'passes':4}
    def validate(self,code):return isinstance(code,dict) and set(code)=={'order','passes'} and isinstance(code['order'],list) and all(type(i)==int for i in code['order']) and sorted(code['order'])==list(range(len(self.edges))) and type(code['passes'])==int and 1<=code['passes']<=4
    def execute(self,code,weights):
        distance=[0,math.inf,math.inf,math.inf,math.inf]
        for _ in range(code['passes']):
            for i in code['order']:
                a,b=self.edges[i];distance[b]=min(distance[b],distance[a]+weights[i])
        return distance
    def evaluate(self,code):
        if not self.validate(code):raise ValueError('Invalid graph instruction')
        # A full |V|-1 pass schedule is safe for this DAG. A single topological pass is also exact.
        order=[self.edges[i][0] for i in code['order']];proof=code['passes']==4 or order==sorted(order)
        return {'errors':0 if proof else 1,'operations':code['passes']*len(self.edges),'complexity':len(code['order']),'verified':proof,'proof':'Bellman-Ford full passes or topological DAG relaxation'}
    def construct(self,check):check();return {'order':sorted(range(len(self.edges)),key=lambda i:self.edges[i][0]),'passes':1}
    def mutate(self,code,rng):
        child={'order':list(code['order']),'passes':code['passes']}
        if rng.random()<.5:child['passes']=rng.randrange(1,5)
        else:
            a,b=rng.sample(range(len(self.edges)),2);child['order'][a],child['order'][b]=child['order'][b],child['order'][a]
        return child
    def crossover(self,a,b,rng):return {'order':list(rng.choice((a,b))['order']),'passes':rng.choice((a,b))['passes']}
    def behavior(self,code,fit):return (fit['errors'],code['passes'],tuple(code['order']))
    def render(self,code):
        return f'''def evolved(weights):
    distance=[0,float('inf'),float('inf'),float('inf'),float('inf')]
    edges={self.edges!r}
    for _ in range({code['passes']}):
        for i in {code['order']!r}:
            a,b=edges[i]
            distance[b]=min(distance[b],distance[a]+weights[i])
    return distance
'''


EXPANDED={p.name:p for p in (BooleanSynthesis(),Quadrature(),RootFinder(),MatrixChain(),GraphRelaxation())}
