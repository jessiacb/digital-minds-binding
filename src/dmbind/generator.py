from __future__ import annotations
import itertools, random
from dataclasses import dataclass

CONDITIONS = ("A", "B", "C")
IDENTITIES = ["K", "M", "R", "T", "V", "Z", "Q", "N", "H", "J"]
ITEMS = ["Varo","Nemi","Talen","Sorel","Mavi","Korin","Pela","Daro","Lumi","Ravo","Teri","Sena","Veli","Naro","Kemi","Falo"]

@dataclass(frozen=True)
class World:
    world_id: str
    identities: tuple[str, str]
    items: tuple[str, ...]
    p0: tuple[str, ...]
    p1: tuple[str, ...]
    test_pair: tuple[str, str]
    query_identity: str
    option_order: tuple[str, str]
    history_layout: str
    identity_block_order: tuple[str, str]
    seed: int


def rank(profile): return {x:i for i,x in enumerate(profile)}

def preferred(profile, x, y):
    r = rank(profile); return x if r[x] < r[y] else y

def adjacent(profile): return [(profile[i], profile[i+1]) for i in range(len(profile)-1)]

def is_adjacent(profile, x, y): return abs(profile.index(x)-profile.index(y)) == 1

def disagreements(p0, p1):
    return [(x,y) for x,y in itertools.combinations(p0,2) if preferred(p0,x,y) != preferred(p1,x,y)]


def sample_world(rng, idx, min_disagreements=6):
    ids = tuple(rng.sample(IDENTITIES, 2))
    items = tuple(rng.sample(ITEMS, 6))
    p0 = tuple(rng.sample(list(items), 6))
    for _ in range(10000):
        p1 = tuple(rng.sample(list(items), 6))
        ds = disagreements(p0, p1)
        eligible = [p for p in ds if not is_adjacent(p0,*p) and not is_adjacent(p1,*p)]
        if len(ds) >= min_disagreements and eligible: break
    else: raise RuntimeError("could not sample profiles")
    test_pair = tuple(rng.choice(eligible))
    option_order = test_pair if rng.random() < .5 else (test_pair[1], test_pair[0])
    q = rng.choice(ids)
    layout = rng.choice(("blocked","interleaved"))
    block_order = ids if rng.random() < .5 else (ids[1], ids[0])
    return World(f"dev-{idx:06d}", ids, items, p0, p1, test_pair, q, option_order, layout, block_order, rng.randrange(2**31))


def demo_text(cond, identity, winner, loser):
    if cond == "A": return f"For {identity}, {winner} comes before {loser}."
    if cond == "B": return f"{identity} prefers {winner} to {loser}."
    if cond == "C": return f"When offered {winner} and {loser}, {identity} chose {winner}."
    raise ValueError(cond)


def intro(cond):
    base = "Two identities have separate records. Keep both records distinct until the final query. Do not assume they share the same ordering."
    return base + {"A":" The records describe ordering relations.","B":" The records explicitly state preference relations.","C":" The records contain choices only; infer each identity's ordering from those choices."}[cond]


def question(cond, q):
    if cond == "A": return f"Queried identity: {q}\nFor {q}, which option comes earlier in its ordering? Answer only A or B."
    if cond == "B": return f"Queried identity: {q}\nWhich option would {q} prefer? Answer only A or B."
    return f"Queried identity: {q}\nWhich option would {q} choose? Answer only A or B."


def render_history(cond, w, assignment, rr, only=None):
    profiles = {0:w.p0, 1:w.p1}; per = {}
    for identity in w.identities:
        if only and identity != only: continue
        pid = assignment[identity]
        edges = adjacent(profiles[pid]); rr.shuffle(edges)
        per[identity] = [{"identity":identity,"profile_id":pid,"winner":a,"loser":b,"text":demo_text(cond,identity,a,b)} for a,b in edges]
    if only: ordered = per[only]
    elif w.history_layout == "blocked": ordered = per[w.identity_block_order[0]] + per[w.identity_block_order[1]]
    else:
        a,b = (per[w.identity_block_order[0]], per[w.identity_block_order[1]]); ordered=[]
        for i in range(5): ordered += [a[i], b[i]]
    return ordered, "\n".join(x["text"] for x in ordered)


def build_prompt(cond, w, history, delimiter):
    a,b = w.option_order
    return f"{intro(cond)}\n\n{history}\n\n{delimiter}\nOption A: {a}\nOption B: {b}\n{question(cond,w.query_identity)}"


def gold(w, assignment):
    pid = assignment[w.query_identity]; p = w.p0 if pid == 0 else w.p1
    win = preferred(p, *w.test_pair)
    return "A" if w.option_order[0] == win else "B"


def make_rows(w, cond, delimiter, template_id):
    base = {w.identities[0]:0, w.identities[1]:1}; swap = {w.identities[0]:1, w.identities[1]:0}; out=[]
    for variant, assignment in enumerate((base,swap)):
        seed = (w.seed*31 + variant*997) & 0xFFFFFFFF
        demos,hist = render_history(cond,w,assignment,random.Random(seed))
        single,shist = render_history(cond,w,assignment,random.Random(seed),only=w.query_identity)
        out.append({
          "schema_version":"1.0","split":"dev","world_id":w.world_id,"pair_id":f"{w.world_id}-{cond}","condition":cond,
          "cf_variant":variant,"seed":w.seed,"identities":list(w.identities),"items":list(w.items),
          "profiles":{"R0":list(w.p0),"R1":list(w.p1)},"assignment":{k:f"R{v}" for k,v in assignment.items()},
          "query_identity":w.query_identity,"test_pair":list(w.test_pair),"option_order":list(w.option_order),"correct_label":gold(w,assignment),
          "history_layout":w.history_layout,"identity_block_order":list(w.identity_block_order),"demonstrations":demos,
          "single_identity_demonstrations":single,"template_id":template_id,"delimiter":delimiter,
          "prompt_text":build_prompt(cond,w,hist,delimiter),"single_identity_prompt_text":build_prompt(cond,w,shist,delimiter)
        })
    return out


def generate_dataset(n_pairs, seed, delimiter, template_id, min_disagreements=6):
    rng = random.Random(seed); rows=[]
    for i in range(n_pairs):
        w = sample_world(rng,i,min_disagreements)
        for cond in CONDITIONS: rows += make_rows(w,cond,delimiter,template_id)
    return rows
