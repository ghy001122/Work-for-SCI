"""Public fold-0 wiring tests. These checkpoints are initialized throwaway copies."""
import argparse
from pathlib import Path
import numpy as np
import torch

from specbridge_v2.data import Cohort
from specbridge_v2.scoring import Roster,write_json
from .asset import Assets,fit_g
from .calibration import C_VALUES,BUDGETS,build_scored_table,calibrate,contexts,select_workpoint,tau_grid
from .models import ActionNetwork
from .training import Example,Predictor,TrainingData,expected_utility,rank_loss,pack_items,train_head


def model_smoke(bundle,run,device="cpu"):
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    data=Cohort(bundle,2026)
    r=Roster(bundle)
    ids=np.flatnonzero(data.folds==0)
    train=np.flatnonzero(data.folds!=0)
    adapt=ids[data.halves[ids]==0]
    held=ids[data.halves[ids]==1]
    record={}
    for foundation in ("S0p_B10","S4_B10"):
        assets=Assets(data,train,foundation,2026,cache_dir=Path(run)/"asset_cache")
        fi={i:assets.base_input(i,data.b[i]) for i in ids}
        ex=[Example(i,str(data.species[i]),item,item.label(data.raman[i],data.mask[i]),1.)
            for i in adapt for item in [fi[i].build(1.,1.)]]
        ds=TrainingData(ex,device)
        if foundation=="S0p_B10":
            oc={}
            high=ds.n.max()
            rows=np.asarray([next(j for j,e in enumerate(ex) if e.species==sp) for sp in ds.species[:8]])
            within,cross=ds.rank_pairs(rows,np.random.default_rng(2026))
            if not cross: raise AssertionError("Fold-0 smoke lacks a legal cross-species ranking pair")
            tx,valid,q,d,y,p=[a[torch.as_tensor(rows,device=device)] for a in ds.arrays]
            for name in ("PhyPeak-Net","PeakAct-Attn"):
                full=ActionNetwork(name,"full").to(device)
                value=full(tx,valid,q,d)
                assert value.shape==(len(rows),65,3) and torch.isfinite(value).all()
                loss=rank_loss(expected_utility(value),cross)
                loss.backward()
                grad=sum(float(v.grad.abs().sum()) for v in full.parameters() if v.grad is not None)
                assert grad>0.
                no=ActionNetwork(name,"none").to(device)
                changed=tx.clone()
                for lo,hi in ((20,24),(28,62)):
                    changed[...,lo:hi]+=1.
                q2=q.clone(); q2[:,0]+=1.
                assert torch.equal(no(tx,valid,q,d),no(changed,valid,q2,d))
                oc[name]=dict(params=sum(p.numel() for p in full.parameters()),ranking_gradient_l1=grad,
                              within_pairs=len(within),cross_species_pairs=len(cross),max_real_atoms=int(high),
                              no_query_identical=True,output_shape=list(value.shape))
            probe=Path(run)/"smoke"/("wiring_"+str(device).replace(":","_"))
            trace=train_head(ds,"PhyPeak-Net","full",True,.25,2026,[1],probe,device)
            loaded=Predictor(probe/"step1.pt",device)
            value=loaded([ex[j].item for j in rows])
            assert all(np.isfinite(v).all() and v.shape==(len(ex[j].item.atoms),3) for j,v in zip(rows,value))
            oc["optimizer_step_and_strict_restore"]=trace[0]
            record["models"]=oc
        model=ActionNetwork("PhyPeak-Net","full").to(device).eval()
        @torch.inference_mode()
        def predict(items):
            pack=pack_items(items,ds.normalizer)
            value=model(*[torch.as_tensor(x,device=device) for x in pack]).cpu().numpy()
            return [vec[:len(item.atoms)] for item,vec in zip(items,value)]
        fold_result={}
        group_by_species={s:j%3 for j,s in enumerate(sorted(set(data.species[adapt])))}
        groups=np.array([group_by_species[s] for s in data.species[adapt]])
        for point,limit in BUDGETS.items():
            gs=np.zeros(len(adapt))
            for k in range(3):
                fit=adapt[groups!=k]
                gs[groups==k]=fit_g([fi[i] for i in fit],fit,r,limit)
            items={c:[fi[i].build(g,c) for i,g in zip(adapt,gs)] for c in C_VALUES}
            chosen,grid=calibrate(build_scored_table(items,predict),r,adapt,point)
            g=fit_g([fi[i] for i in adapt],adapt,r,limit)
            def inference():
                target=[fi[i].build(g,chosen["c_base"]) for i in held[:3]]
                ctx=contexts(target,predict(target),chosen["w_mse"])
                actions=[v.choose(chosen["tau"]) for v in ctx]
                return actions,np.stack([c.item.render(a) for c,a in zip(ctx,actions)])
            initial=inference()
            y,mask=r.table["raman"][held].copy(),r.table["raman_mask"][held].copy()
            try:
                r.table["raman"][held]=y[::-1]
                r.table["raman_mask"][held]=mask[::-1]
                final=inference()
            finally:
                r.table["raman"][held]=y
                r.table["raman_mask"][held]=mask
            assert initial[0]==final[0] and np.array_equal(initial[1],final[1])
            assert len(grid)==96 and len(set(data.species[adapt]))==11
            fold_result[point]=dict(held_labels_invariant=True,slots=96,selected_slot=chosen["slot"],
                                    adapt_fp=chosen["actual_fp"],selected_Q=chosen["Q"])
        record[foundation]=fold_result
    # Distinguish the updated Q-first rule from the stale recall-first contract.
    base=dict(actual_fp=1.,mean_actions=0.,c_base=1.,w_mse=.25,slot=0,tau=0.)
    low=dict(base,Q=-1.,recall=.70)
    high=dict(base,Q=1.,recall=.40)
    assert select_workpoint([low,high],"fp100")["Q"]==1.
    almost=dict(high,actual_fp=1.0000000000001,Q=8.)
    assert select_workpoint([high,almost],"fp100")["actual_fp"]==1.
    record["unrounded_q_first"]=True
    quantiles=tau_grid([np.array([1]),np.array([2,3,4,5]),np.array([6])],["A","A","B"])
    assert quantiles[1]==5 and quantiles[2]==6
    record["weighted_median_at_exact_empirical_boundary"]=float(quantiles[1])
    record["device"]=str(device)
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    args=p.parse_args()
    result=model_smoke(args.bundle,args.run,args.device)
    write_json(args.run/"smoke"/f"action_models_{args.device.replace(':','_')}.json",result)
    print(result,flush=True)
