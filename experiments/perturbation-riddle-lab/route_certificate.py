"""Exact fail-closed routing for structured riddle facts, not a language model.

Every listed edge is a possible move. Choices are independent across vertices.
Terminal names are explicit. A reachable unsettled exit, dead end or cycle
makes a unique terminal uncertifiable even when some routes reach it.
"""
from collections import deque
from dataclasses import dataclass
from time import perf_counter
import argparse, json, random

@dataclass(frozen=True)
class Certificate:
    status: str
    endpoint: str | None
    paths: tuple[tuple[str, ...], ...]

def certify(origin, graph, terminals, *, max_nodes=4096, max_edges=32768):
    terminals=set(terminals)
    if max_nodes<1 or max_edges<0:
        raise ValueError("bad graph limits")
    parent={origin:None}
    adjacency={}
    q=deque([origin])
    terminals_seen=set()
    dead=set()
    count=0
    while q:
        v=q.popleft()
        if v in terminals:
            terminals_seen.add(v)
            adjacency[v]=()
            continue
        ns=[]
        for t in graph.get(v, ()):
            count+=1
            if count>max_edges:
                return Certificate("budget",None,())
            ns.append(t)
        ns=tuple(sorted(set(ns)))
        adjacency[v]=ns
        if not ns:dead.add(v)
        for t in ns:
            if t not in parent:
                if len(parent)>=max_nodes:
                    return Certificate("budget",None,())
                parent[t]=v
                q.append(t)
    def path(v):
        p=[]
        while v is not None:
            p.append(v);v=parent[v]
        return tuple(reversed(p))
    if len(terminals_seen)>1:
        return Certificate("ambiguous",None,tuple(path(v) for v in sorted(terminals_seen)[:2]))
    if dead:
        v=min(dead)
        return Certificate("dead_end",None,(path(v),))
    # Iterative DFS produces a repeatable reachable cycle witness (if any).
    active={origin}
    closed=set()
    stack=[(origin,iter(adjacency[origin]))]
    while stack:
        v,children=stack[-1]
        t=next(children,None)
        if t is None:
            stack.pop();closed.add(v);active.remove(v)
        elif t in active:
            return Certificate("cycle",None,(tuple(v0 for v0,_ in stack)+(t,),))
        elif t not in closed:
            active.add(t);stack.append((t,iter(adjacency[t])))
    if len(terminals_seen)!=1:raise AssertionError("finite nonempty acyclic graph without a leaf")
    end=next(iter(terminals_seen))
    return Certificate("certified",end,(path(end),))

def brute(origin,g,terminals,max_worlds=100000):
    """Small test oracle: enumerate paths without sharing DAG work."""
    endpoint=set()
    pending=[(origin,())]
    steps=0
    while pending:
        v,path=pending.pop()
        steps+=1
        if steps>max_worlds:raise ValueError("brute exceeds fixture scope")
        if v in terminals:
            endpoint.add(v)
        elif v in path or not g.get(v):
            return None
        else:pending.extend((t,path+(v,)) for t in g[v])
    return next(iter(endpoint)) if len(endpoint)==1 else None

def audit():
    rng=random.Random(81763)
    random_worlds=0
    for size in range(2,11):
        nodes=list(map(str,range(size)))
        for _ in range(300):
            g={v:rng.sample(nodes,rng.randint(0,min(3,size))) for v in nodes}
            ends=set(rng.sample(nodes,min(2,size)))
            origin=rng.choice(nodes)
            a=certify(origin,g,ends)
            expected=brute(origin,g,ends)
            assert a.endpoint==expected,(origin,g,ends,a,expected)
            for p in a.paths:
                assert p[0]==origin
                assert all(y in g[x] for x,y in zip(p,p[1:]))
            if a.status=="cycle":assert a.paths[0][-1] in a.paths[0][:-1]
            random_worlds+=1
    out={}
    for n in (24,48,72,144,512):
        g={}
        for i in range(n):
            here="start"+str(i);next_v="start"+str(i+1) if i+1<n else "SAFE"
            g[here]=["near"+str(i),"far"+str(i)]
            g["near"+str(i)]=[next_v];g["far"+str(i)]=[next_v]
        goals={"SAFE","OTHER"}
        cases={
          "baseline":(g,"certified"),
          "irrelevant_cycle":({**g,"hidden":["hidden"]},"certified"),
          "live_exit_flip":({**g,"far"+str(n//2):["OTHER"]},"ambiguous"),
          "suspended_record":({**g,"far"+str(n//2):["unset"]},"dead_end"),
          "live_cycle":({**g,"far"+str(n//2):["start"+str(n//2)]},"cycle"),
        }
        result={}
        for k,(data,reason) in cases.items():
            t=perf_counter()
            a=certify("start0",data,goals)
            result[k]=dict(status=a.status,endpoint=a.endpoint,elapsed_us=(perf_counter()-t)*1e6)
            assert a.status==reason
            if reason=="certified":assert a.endpoint=="SAFE"
        out[n]=result
    assert certify("root",{"root":["a","b","c"]},{"a"},max_edges=2).status=="budget"
    assert certify("root",{"root":["a","b","c"]},{"a"},max_nodes=2).status=="budget"
    return dict(random_worlds_checked=random_worlds,reconverging_diamonds=out)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out")
    a=p.parse_args()
    s=json.dumps(audit(),indent=2)+"\n"
    if a.out:
        with open(a.out,"w",encoding="utf-8") as f:f.write(s)
    print(s)
