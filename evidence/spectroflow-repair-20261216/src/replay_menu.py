"""Re-render and re-detect all 45,399 core actions. Labels enter only after rendering."""
from collections import Counter
import csv
import numpy as np
from archives import ROOT, load_prediction
from menu import make_menu
from frozen_geometry import Truth


def rows(name):
    with (ROOT/"tables"/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def coords(values):
    return "|".join(map(str, sorted(values)))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    book = {(int(r["fold"]),int(r["row"]),int(r["index"])):r for r in rows("menu")}
    assert len(book) == 45399
    actions = {(int(r["fold"]),int(r["row"])):r for r in rows("actions") if r["model"]=="Repair"}
    hard = {(int(r["i"]),int(r["nu"])) for r in rows("identities") if r["all_miss"]=="True"}
    assert len(hard)==537
    with np.load(ROOT.parent/"rpa-former-20261212/cache/inputs2026.npz",allow_pickle=False) as z:
        truths = [Truth(y,m) for y,m in zip(z["y"], z["ym"])]
        names = z["ids"]
    count = Counter()
    reachable, first, released = set(),set(),set()
    for f in range(4):
        name = "t"+"0123".replace(str(f),"")+"_q"+str(f)
        z = load_prediction(name)
        path = ROOT.parent/"spectroflow-20261216/inputs"/name
        with np.load(path/"shared.npz",allow_pickle=False) as p:
            bases,width = p["bases"],p["width"]
            np.testing.assert_array_equal(z["i"],p["i"])
        with np.load(path/"a0.npz",allow_pickle=False) as p:
            nu,valid = p["nu"][:,0],p["valid"][:,0]
        with np.load(ROOT/"inputs"/(name+".npz"),allow_pickle=False) as p:
            amp,source,member = float(p["amp"]),p["source"],p["member"]
        scores = z["logits_Repair"].mean(axis=0,dtype="d")
        for j,i in enumerate(z["i"]):
            a = actions.pop((f,j))
            s = z["S"][j]
            menu = make_menu(s,bases[j],nu[j],width[j],valid[j],amp)
            assert len(menu) == int(z["legal"][j].sum())
            t = truths[i]
            (_,old_fp,_),pairs,_ = t.evaluate(s,True)
            old = set(dict(pairs))
            picks = (int(a["top"]), int(a["pick"]))
            ok = []
            for k,action in enumerate(menu):
                r = book.pop((f,j,k))
                alt = action["kind"]=="alt"
                assert a["specimen"] == r["specimen"] == names[i]
                assert action["src"] == r["arm"] and action["kind"].upper()==r["kind"]
                assert int(r["family"]) == action["k"]
                if not alt:
                    donors = source[j,member[j,action["k"]]]
                    assert "|".join(names[u] for u in donors if u>=0)==r["donors"]
                for c,w in enumerate(("rank_logit","gate_logit")):
                    assert abs(scores[c,j,k]-float(r[w]))<1e-10
                (_,fp,_),pairs,_ = t.evaluate(action["y"],True)
                now = set(dict(pairs))
                gain,loss = now-old,old-now
                supported = alt or t.mask[int((action["detected"]-180)/2)]
                good = supported and not loss and ((gain and fp<=old_fp) or (alt and fp<old_fp))
                ok.append(bool(good))
                assert coords(gain)==r["new"] and coords(loss)==r["lost"]
                assert (int(supported),int(bool(good)),int(fp-old_fp)) == tuple(
                    int(r[b]) for b in ("supported","success","delta_fp"))
                if z["c"][j]:
                    keys = {(i,v) for v in gain} & hard
                    reachable.update(keys)
                    if k==picks[0]:
                        first.update(keys)
                    if k==picks[1]:
                        released.update(keys)
            assert picks[1]==z["pick_Repair"][j]
            if z["c"][j]:
                assert a["mode"] in ("JOINT","KEEP")
                top = ok[picks[0]] if picks[0]>=0 else False
                assert int(any(ok))==int(a["positive"]) and int(top)==int(a["top_success"])
                count.update(available=int(any(ok)),first=int(top))
                if a["mode"]=="JOINT":
                    count.update(active=1,active_available=int(any(ok)),active_first=int(top),
                                 released=int(picks[1]>=0),success=int(picks[1]>=0 and ok[picks[1]]))
        print(name,"checked",flush=True)
    assert not book and not actions
    assert count == dict(available=516,first=32,active=480,active_available=380,
                         active_first=23,released=38,success=3),count
    assert (len(reachable),len(first),len(released)) == (403,5,1)
    assert {(names[i],nu) for i,nu in released} == {("pair-R050059",244)}
    print("PASS. 45,399 actions.",dict(count))
    print("Of 537 identities missed across all four conditions, 403 reachable, 5 ranked first, 1 released.")


if __name__ == "__main__":
    main()
