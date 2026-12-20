"""Small reusable deterministic workers with independent verification functions."""
from fractions import Fraction
from itertools import product
import math


def rational(data,check):
    a=Fraction(str(data['a'])); b=Fraction(str(data['b'])); op=data['op']; check()
    if op not in ('+','-','*','/'): raise ValueError('Unknown rational operation')
    result={'+':lambda:a+b,'-':lambda:a-b,'*':lambda:a*b,'/':lambda:a/b}[op]()
    return {'numerator':result.numerator,'denominator':result.denominator}


def sat_count(data,check):
    width=data['width']; clauses=data['clauses']
    if type(width)!=int or not 1<=width<=12 or len(clauses)>128: raise ValueError('SAT bounds')
    if any(not clause or any(type(lit)!=int or not 1<=abs(lit)<=width for lit in clause) for clause in clauses): raise ValueError('SAT literal')
    try:
        import z3
    except ImportError:
        return {'count':exhaustive_sat(data,check),'backend':'exhaustive'}
    bits=[z3.Bool(f'x{i}') for i in range(width)]; solver=z3.Solver(); solver.set(timeout=1000)
    for clause in clauses: solver.add(z3.Or(*(bits[lit-1] if lit>0 else z3.Not(bits[-lit-1]) for lit in clause)))
    count=0
    while True:
        check(); status=solver.check()
        if status==z3.unsat: break
        if status!=z3.sat: raise TimeoutError('SMT solver returned unknown')
        model=solver.model(); assignment=[z3.is_true(model.eval(bit,model_completion=True)) for bit in bits]
        solver.add(z3.Or(*(bit!=value for bit,value in zip(bits,assignment)))); count+=1
    return {'count':count,'backend':'z3','solver':z3.get_version_string()}


def exhaustive_sat(data,check=lambda:None):
    count=0
    for bits in product((False,True),repeat=data['width']):
        check(); count+=all(any(bits[abs(lit)-1]==(lit>0) for lit in clause) for clause in data['clauses'])
    return count


def matrix(data,check):
    a,b=data['a'],data['b']
    if not a or not b or len(a)>64 or len(b)>64 or len(b[0])>64 or any(len(row)!=len(b) for row in a) or any(len(row)!=len(b[0]) for row in b): raise ValueError('Matrix bounds/dimensions')
    if any(type(v)!=int or abs(v)>1_000_000 for row in a+b for v in row): raise ValueError('Matrix scalar bounds')
    result=[]
    for row in a:
        check(); result.append([sum(x*y for x,y in zip(row,col)) for col in zip(*b)])
    return {'matrix':result}


def register(registry):
    registry.register('exact-rational',lambda data,_,check:rational(data,check),lambda d,_,r:r==rational(d,lambda:None))
    registry.register('sat-count',lambda data,_,check:sat_count(data,check),lambda d,_,r:r['count']==exhaustive_sat(d))
    def matrix_verify(data,_,result):
        a,b=data['a'],data['b']; out=result['matrix']; expected=[[0]*len(b[0]) for _ in a]
        for i in range(len(a)):
            for k in range(len(b)):
                for j in range(len(b[0])): expected[i][j]+=a[i][k]*b[k][j]
        return out==expected
    registry.register('matrix-multiply',lambda d,_,check:matrix(d,check),matrix_verify)
    return registry
