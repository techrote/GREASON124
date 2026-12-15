"""Separate coherent-chain hypotheses from proof via authoritative directions."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Edge:
    left:str
    right:str
    lower:float
    upper:float
    locked:int=0  # +1 means left→right, -1 means right→left; not model confidence.

def review_chain(start,ends,edges):
    """Return candidate + bounds, or explicit abstention; never infer lock flags."""
    graph={}
    orient={}
    for e in edges:
        if e.left==e.right or (e.left,e.right) in orient or e.locked not in (-1,0,1):
            return {"status":"abstain","why":"duplicate/self edge or invalid lock"}
        if not all(map(math.isfinite,(e.lower,e.upper))) or e.upper<e.lower:
            return {"status":"abstain","why":"invalid score interval"}
        orient[e.left,e.right]=(e.lower,e.upper,e.locked)
        orient[e.right,e.left]=(-e.upper,-e.lower,-e.locked)
        graph.setdefault(e.left,set()).add(e.right);graph.setdefault(e.right,set()).add(e.left)
    if start not in graph:return {"status":"abstain","why":"missing start"}
    comp={start};todo=[start]
    for node in todo:
        for nxt in graph[node]:
            if nxt not in comp:comp.add(nxt);todo.append(nxt)
    tips=sorted(node for node in comp if len(graph[node])==1)
    if len(tips)!=2 or start in tips or set(tips)!=set(ends) or any(len(graph[n])>2 for n in comp):
        return {"status":"abstain","why":"not a single query chain with two distinct labelled ends"}
    path=[tips[0]]
    while path[-1]!=tips[1]:
        candidates=graph[path[-1]]-set(path)
        if len(candidates)!=1:return {"status":"abstain","why":"cannot traverse chain"}
        path.append(candidates.pop())
    if len(path)!=len(comp):return {"status":"abstain","why":"incomplete chain"}
    ordered=[orient[a,b] for a,b in zip(path,path[1:])]
    locked={c for _,_,c in ordered if c}
    weak=[(lo,hi) for lo,hi,c in ordered if not c]
    if len(locked)>1:return {"status":"abstain","why":"authoritative arrows contradict a coherent chain"}
    lo=sum(lo for lo,hi in weak);hi=sum(hi for lo,hi in weak)
    interval=[lo,hi]
    if locked:
        sign=next(iter(locked))
        if not weak:return {"status":"certified_chain","terminal": tips[sign>0],"path":path if sign>0 else path[::-1]}
        # One authoritative edge selects the permitted coherent orientation,
        # but this does not make every unlabelled arrow authoritative.
        if (sign==1 and hi<0) or (sign==-1 and lo>0):
            return {"status":"abstain","why":"unlocked evidence strongly opposes authoritative arrows","unlocked_interval":interval}
        return {"status":"conditional_chain","terminal":tips[sign>0],"unlocked_interval":interval,"locked_direction":sign}
    if lo<=0<=hi:return {"status":"abstain","why":"direction could reverse inside score interval","unlocked_interval":interval}
    return {"status":"inferred_chain","terminal":tips[lo>0],"unlocked_interval":interval}

def fixture_checks():
    ends=("A","D")
    def make(es):
        return review_chain("B",ends,[Edge(a,b,*w) for ((a,b),w) in zip((("A","B"),("B","C"),("C","D")),es)])
    cases={
     "coherent_authority":(make([(1,1,1)]*3),"certified_chain","D"),
     "locked_dead_end":(make([(1,1,1),(1,1,1),(-1,-1,-1)]),"abstain",None),
     "locked_fork":(make([(-1,-1,-1),(1,1,1),(1,1,1)]),"abstain",None),
     "one_locked_others_uncertain":(make([(1,1,1),(-.3,1,0),(-.1,.9,0)]),"conditional_chain","D"),
     "uncertain_path_disagreement":(make([(-.1,.2,0),(-.1,.2,0),(-.2,.3,0)]),"abstain",None),
     "soft_noise_tolerated":(make([(1,2,0),(-.8,.2,0),(1,2,0)]),"inferred_chain","D"),
     "evidence_opposes_lock":(make([(1,1,1),(-2,-1,0),(-2,-1,0)]),"abstain",None),
    }
    for name,(result,expected,terminal) in cases.items():
        assert result["status"]==expected and result.get("terminal")==terminal,(name,result)
    return {n:r for n,(r,_,_) in cases.items()}

if __name__=="__main__":
    import json
    print(json.dumps(fixture_checks(),indent=2))
