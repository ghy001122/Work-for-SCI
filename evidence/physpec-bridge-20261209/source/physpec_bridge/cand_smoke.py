"""Public fold-0 non-destructive tests of real specimen geometry and counterfactuals."""
import numpy as np
from specbridge_v2.data import Cohort
from specbridge_v2.scoring import Roster
from .asset import Assets
from .geometry import RAMAN, Truth, profile
from .features import QueryFeatures


def run(bundle,cache_dir,seed=2026,baseline_map=None):
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        return _run(bundle,cache_dir,seed,baseline_map)


def _run(bundle,cache_dir,seed,baseline_map):
    d=Cohort(bundle,seed,baseline_map)
    roster=Roster(bundle)
    fit=np.flatnonzero(d.folds!=0)
    rows=np.flatnonzero(d.folds==0)
    asset=Assets(d,fit,"S0p",seed,cache_dir)
    types=set()
    triplet_score=None
    adjust_count=0
    combinations_checked=0
    swapped_features=0
    max_bound=0.
    for i in rows:
        fi=asset.base_input(i,d.b[i])
        g=.85
        c=.92
        legal_swap=roster.lookup[roster.swap_ids[i]]
        common=d.ir_mask[i]&d.ir_mask[legal_swap]
        intervention=np.where(common,d.ir[legal_swap],d.ir[i])
        ac=fi.build(g,c)
        swap=fi.build(g,c,query_ir=intervention)
        assert np.array_equal(ac.base,swap.base) and np.array_equal(ac.render(()),fi.base(g,c))
        assert [a.uid for a in ac.atoms]==[a.uid for a in swap.atoms]
        assert all(np.array_equal(a.delta,b.delta) for a,b in zip(ac.atoms,swap.atoms))
        assert np.array_equal(ac.features[:,:20],swap.features[:,:20])
        swapped_features+=int(not np.array_equal(ac.features[:,20:62],swap.features[:,20:62]))
        assert d.species[i] not in asset.fit_species
        types.update(a.kind for a in ac.atoms)
        groups={}
        for j,a in enumerate(ac.atoms):
            if a.kind=="Adjust":
                groups.setdefault(a.parent,{})[a.level]=j
        for ids in groups.values():
            assert set(ids)==set(range(4))
            parent=-ac.atoms[ids[0]].delta
            for l,alpha in enumerate((0.,.35,.70,1.35)):
                err=np.abs(ac.render([ids[l]])-(ac.base+(alpha-1)*parent)).max()
                max_bound=max(max_bound,float(err))
                assert err<1e-10 and np.array_equal(ac.render([ids[l]],0.),ac.render([ids[l]]))
                adjust_count+=1
        u=np.array([(.1+j/200) for j in range(len(ac.atoms))])
        fp=np.linspace(-1.,1.,len(u))
        best=ac.best_by_k(u,fp)
        assert ac.choose(best,u,fp,np.inf)==()
        for tau in (0.,.10,.15):
            sets=[ac.choose(best,u,fp,tau,k) for k in (1,2,3)]
            values=[sum(u[j] for j in s)-len(s)*tau for s in sets]
            assert np.min(np.diff(values))>=-1e-12
        # Decode a forced triple when available; lower-order alternatives must be retained.
        if best[3] is not None:
            ix=best[3]
            assert all(ac.compatible[j,k] for j in ix for k in ix if j!=k)
            pred=ac.render(ix)
            v=Truth(d.raman[i],d.mask[i]).evaluate(pred)
            s=roster.measure([i],pred[None],ledger=False)[0].iloc[0]
            assert np.array_equal(v[:2],np.array([s.tp,s.fp]))
            assert np.isclose(v[2],s.rmse**2,rtol=1e-12,atol=1e-12)
            triplet_score=v.tolist()
            combinations_checked+=1
        if len(types)==3 and triplet_score is not None and swapped_features and adjust_count:
            break
    assert types=={"Adjust","Revive","Insert"} and triplet_score is not None and swapped_features and adjust_count
    m=np.ones(625,bool)
    m[220]=False
    for eta in (0.,.4):
        p=profile(208,.37,8.,m,eta)
        assert p[208]==.37 and np.isclose(p[206],.185) and np.isclose(p[210],.185)
        assert np.all(p[220:]==0)
        if not eta:
            assert np.isclose(p[209],.37*np.exp(-4*np.log(2)*(2/8)**2))
    from .geometry import IR
    query=np.zeros((2,1814))
    query[1]=1.
    for freq,height in ((2300,1.),(500,.8),(3530,.5)):
        query[0,int((freq-374)/2)]=height
    fixture=QueryFeatures(query,query,asset.basis).local(900)
    assert fixture[35+2]==1 and fixture[35+4]==0 and fixture[28+4]==0
    return dict(passed=True,fold=0,fit_species=len(asset.fit_species),checked_specimens=int(combinations_checked),
                atom_types=sorted(types),adjust_level_checks=adjust_count,adjust_max_abs_error=max_bound,
                official_full_render_triple_counts_mse=triplet_score,swap_changed_feature_sets=int(swapped_features),
                off_and_fixed_amplitude_identity=True,gaussian_and_pseudovoigt_halfheight=True,
                signed_harmonic_1400_valid=True,signed_harmonic_negative400_invalid=True)
