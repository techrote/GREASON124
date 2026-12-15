"""Separate untouched-template and very-long directed evaluations."""
from collections import Counter
import random
from directional_text import STYLES, NOTES, WORD
from riddles import LABELS, digest, solve

HELDOUT=(
    ("The authorized itinerary originating at {a} will ultimately terminate at {b}.",
     "According to the verified ledger, the immediate predecessor of stop {b} is station {a}."),
    ("Before reaching {b}, the verified route must visit {a}.",
     "The verified route must visit {a} before it reaches {b}."),
    ("After leaving {a}, the certified track visits {b}.",
     "The certified track visits {b} after departing stop {a}."),
    ("The accepted successor of hub {a} is the arrival point {b}.",
     "The official route enters {b} after it departs from {a}."),
    ("Stop {a} precedes arrival at {b} in the official dispatch.",
     "Official dispatch: {b} is reached after {a} is cleared."),
)
HELDOUT_NOTES=(
    ("Disregard the chart claiming that a route originating at {a} terminates at {b}.",
     "Disregard an unsigned dispatch placing {b} immediately after {a}."),
    ("Unverified debris says {a} precedes a landing at {b}.",
     "Unverified debris says the immediate predecessor of {b} was {a}."),
)

def scenario(split,idx,seed,orientation=False,forced_depth=None):
    rng=random.Random(int(digest([split,idx,seed]),16))
    depth=rng.randint(12,15) if orientation and split=="compound" else (rng.randint(8,11) if orientation and split=="long" else (rng.randint(4,7) if split in {"long","compound"} else rng.randint(1,3)))
    if split in {"superlong","compound24"}:
        depth=rng.randint(18,24)
    if split=="compound36":
        depth=rng.randint(28,36)
    if forced_depth is not None:
        assert split=='compound36' and 28<=forced_depth<=80
        depth=forced_depth
    if split=="frontier":
        depth=rng.randint(4,11)
    start_id={"train":0,"match":1000,"long":2000,"decoys":3000,"unseen":4000,"compound":5000,"superlong":6000,"frontier":7000,"compound24":8000,"compound36":9000}[split]
    alias=rng.sample(range(start_id,start_id+950),4*(depth+1))
    chains=[["N%04d"%v for v in alias[i:i+depth+1]] for i in range(0,len(alias),depth+1)]
    query,alternate,*others=rng.sample(chains,4)
    start=query[0]
    ends=[c[-1] for c in chains]
    choices=rng.sample(["P0","P1","P2","P3"],4)
    items=dict(zip(ends,rng.sample(choices,4)))
    forks=[query,[start]+alternate[1:],*others] if orientation else chains
    facts=[(branch,a,b) for branch,c in enumerate(forks) for a,b in zip(c,c[1:])]
    links={a:b for _,a,b in facts}
    # Four equal-length components. Swapping the two entry edges preserves
    # in/out-degree, how many nodes reach each terminal, word inventory and length.
    styles=HELDOUT if split in {"frontier","compound24","compound36"} else STYLES
    edge_render=[rng.choice(rng.choice(styles)) for _ in facts]
    # Both nuisance variants use the same sentences with two endpoints swapped.
    n_notes=(16 if split in {"compound24","compound36"} else (4 if split=="frontier" else 1))
    note_specs=[(a,rng.choice(rng.choice(HELDOUT_NOTES if split in {"frontier","compound24","compound36"} else NOTES))) for a in
                [start]+rng.choices([n for c in chains for n in c[:-1]],k=n_notes-1)]
    order=[("edge",i) for i in range(len(facts))]+[("item",a) for a in ends]+[("note",i) for i in range(n_notes*2)]
    rng.shuffle(order)
    worlds=[]
    for proof in (0,1):
        if orientation:
            # The selected branch runs outward. The other comes inward
            # along the same undirected chain.
            directed=[(b,a) if branch<2 and branch!=proof else (a,b) for branch,a,b in facts]
            true=dict(directed)
            if len(true)!=len(directed):
                raise AssertionError("ambiguous outgoing edge")
            if {frozenset(edge) for edge in directed}!={frozenset((a,b)) for _,a,b in facts}:
                raise AssertionError("orientation edit changed topology")
        else:
            true=dict(links)
            if proof:
                true[start],true[alternate[0]]=true[alternate[0]],true[start]
            directed=[(a,true[a]) for _,a,b in facts]
        goal,trail=solve(start,true,items)
        for cue in (0,1):
            notes=[query[-1],alternate[-1]][::1 if not cue else -1]
            fact_lines=[]
            for kind,x in order:
                if kind=="edge":
                    left,right=directed[x]
                    fact_lines.append(edge_render[x].format(a=left,b=right))
                elif kind=="item":
                    fact_lines.append(f"At {x} the exhibit is {items[x]}.")
                else:
                    a,tpl=note_specs[x//2]
                    # Counterbalance same rumour template and start across notes.
                    # Mark the leading entry through text so a cue baseline is possible.
                    fact_lines.append(("Report one. " if x%2==0 else "Report two. ")
                                      +tpl.format(a=a,b=notes[x%2]))
            prompt="\n".join([*fact_lines,f"Start at {start}. Which exhibit is at the last stop?",
                              *(f"{letter}: {choice}" for letter,choice in zip(LABELS,choices)),"Answer:"])
            worlds.append(dict(prompt=prompt,gold=choices.index(goal),cue=choices.index(items[notes[0]]),trail=trail,proof=proof,nuisance=cue))
    bags=[Counter(WORD.findall(w["prompt"].lower())) for w in worlds]
    if any(b!=bags[0] for b in bags) or len({w["prompt"] for w in worlds})!=4:
        raise AssertionError("non-matched world surfaces")
    a,b,c,d=worlds
    if not (a["gold"]==b["gold"]!=c["gold"]==d["gold"] and a["cue"]==c["cue"]!=b["cue"]==d["cue"]
            and sum(w["cue"]==w["gold"] for w in worlds)==2):
        raise AssertionError("factors not independent")
    return dict(id=f"{split}-{seed}-{idx}",depth=depth,worlds=worlds)

