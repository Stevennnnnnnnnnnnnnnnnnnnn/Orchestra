"""Closed, bounded expression interpreter. No source evaluation or external actions."""
from dataclasses import dataclass
import keyword,re

ARITY={'+':2,'-':2,'*':2,'and':2,'or':2,'xor':2,'not':1,'lt':2,'if':3}


@dataclass(frozen=True)
class Policy:
    max_nodes:int=127
    max_depth:int=16
    max_steps:int=127
    max_abs:int=10**12

    def __post_init__(self):
        if any(type(v)!=int or v<1 for v in (self.max_nodes,self.max_depth,self.max_steps,self.max_abs)) or self.max_depth>32 or self.max_nodes>4096 or self.max_steps>4096 or self.max_abs>10**100:raise ValueError('Policy limit')


def validate(tree,variables,policy=Policy()):
    variables=set(variables)
    if any(type(v)!=str or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,31}',v) or keyword.iskeyword(v) for v in variables):raise ValueError('Unsafe variable name')
    stack=[(tree,0)];nodes=0
    while stack:
        node,depth=stack.pop();nodes+=1
        if nodes>policy.max_nodes or depth>policy.max_depth:raise ValueError('Program shape budget')
        if type(node)==int:
            if abs(node)>policy.max_abs:raise ValueError('Literal magnitude')
        elif type(node)==str:
            if node not in variables:raise ValueError('Unknown variable')
        elif type(node)==list:
            if not node or type(node[0])!=str or node[0] not in ARITY or len(node)!=ARITY[node[0]]+1:raise ValueError('Operation not allowed')
            stack.extend((child,depth+1) for child in node[1:])
        else:raise ValueError('Unsupported data type')
    return nodes


def execute(tree,inputs,policy=Policy()):
    if type(inputs)!=dict or any(type(k)!=str or type(v)!=int or abs(v)>policy.max_abs for k,v in inputs.items()):raise ValueError('Input type or size')
    validate(tree,inputs,policy);steps=0
    def visit(node):
        nonlocal steps
        steps+=1
        if steps>policy.max_steps:raise ValueError('Instruction budget')
        if type(node)==int:return node
        if type(node)==str:return inputs[node]
        op=node[0];a=visit(node[1])
        if op=='if':return visit(node[2] if a else node[3])
        if op=='not':return int(not a)
        b=visit(node[2])
        if op=='+':out=a+b
        elif op=='-':out=a-b
        elif op=='*':out=a*b
        elif op=='and':out=int(bool(a) and bool(b))
        elif op=='or':out=int(bool(a) or bool(b))
        elif op=='xor':out=int(bool(a)^bool(b))
        elif op=='lt':out=int(a<b)
        else:raise ValueError('Invalid operation')
        if abs(out)>policy.max_abs:raise ValueError('Intermediate magnitude budget')
        return out
    return visit(tree)


def render(tree,variables):
    validate(tree,variables)
    def show(node):
        if type(node)!=list:return str(node)
        op=node[0];args=[show(a) for a in node[1:]]
        if op=='not':return f'int(not {args[0]})'
        if op=='if':return f'({args[1]} if {args[0]} else {args[2]})'
        if op in ('and','or'):return f'int(bool({args[0]}) {op} bool({args[1]}))'
        if op=='xor':return f'int(bool({args[0]}) ^ bool({args[1]}))'
        if op=='lt':return f'int({args[0]} < {args[1]})'
        return f'({args[0]} {op} {args[1]})'
    return 'def evolved('+', '.join(variables)+'):\n    return '+show(tree)+'\n'
