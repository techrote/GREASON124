"""An endpoint vote is not certification of a supplied directed proof."""
import ast
from pathlib import Path
import unittest

def load_consensus():
    # Load just the decoder function; no Torch or model required.
    p=Path(__file__).with_name("lfm_chain_consensus.py")
    node=next(n for n in ast.parse(p.read_text()).body
              if isinstance(n,ast.FunctionDef) and n.name=="path_consensus")
    ns={}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),"exec"),ns)
    return ns["path_consensus"]

def certify_directed(case, confirmed):
    start,clauses,items,options=case
    successors={}
    for tag,a,b in clauses:
        # "confirmed" is authoritative structured direction, not inferred
        # language-model confidence. None means an untrusted record.
        v=confirmed[tag]
        if v is None:continue
        if v not in (0,1):raise ValueError("expected an authoritative direction bit")
        if v:a,b=b,a
        successors.setdefault(a,set()).add(b)
    seen=set()
    u=start
    while True:
        if u in seen:return -1,"directed_cycle"
        seen.add(u)
        ext=successors.get(u,set())
        if len(ext)>1:return -1,"directed_fork"
        if not ext:
            if items.get(u) in options:return options.index(items[u]),"certified"
            return -1,"directed_dead_end"
        u=next(iter(ext))

class AuthorityTest(unittest.TestCase):
    def setUp(self):
        self.case=("Q",[("a","A","Q"),("q","Q","X"),("x","X","B")],{"A":"P0","B":"P1"},["P0","P1"])
        self.vote=load_consensus()
    def exercise(self,bits,correct,state):
        evidence={k:(1. if not v else -1.,-1.) for k,v in bits.items()}
        self.assertEqual(self.vote(self.case,evidence),(1,"ok"))
        self.assertEqual(certify_directed(self.case,bits),(correct,state))
    def test_coherent_chain(self):
        self.exercise({"a":0,"q":0,"x":0},1,"certified")
    def test_directed_fork_undirected_path(self):
        self.exercise({"a":1,"q":0,"x":0},-1,"directed_fork")
    def test_directed_dead_end_undirected_path(self):
        self.exercise({"a":0,"q":0,"x":1},-1,"directed_dead_end")

if __name__=="__main__": unittest.main(verbosity=2)
