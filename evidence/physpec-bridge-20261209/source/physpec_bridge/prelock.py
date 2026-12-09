"""Apply the registered engineering replay between the first two complete models and the no-query arms."""
import json
from pathlib import Path
from specbridge_v2.scoring import write_json


def reconcile_first_release(a):
    name="PhyPeak-Net_S0p_B10_full"
    if (a.seed,a.model,a.foundation,a.query,a.repair,a.no_harmonic,a.fold)!=(
            2026,"PhyPeak-Net","S0p_B10","none","original",False,None):
        return
    run=Path(a.run)
    # Direct one-off workers do not own the GPU queue. Only the registered scheduler invokes this handover.
    current=run/"queue/current.json"
    if not current.is_file() or json.loads(current.read_text()).get("step")!="train-2026-PhyPeak-Net_S0p_B10_none":
        return
    receipt=run/"engineering/initial_revision_gateway.json"
    if receipt.is_file():return
    from .train_replay import checkpoint_audit
    from .selection import refresh_inner_ranks, reconcile_changed_steps
    checkpoint_audit(a.bundle,run,name,2026,a.device,range(4))
    for arm in (name,"PhyPeak-Net_S4_B10_full"):
        changes=refresh_inner_ranks(a.bundle,run,arm)
        reconcile_changed_steps(run,a.bundle,changes,a.device)
    write_json(receipt,dict(step="before_registered_no_query_arm",primary_arm=name,
                            frozen_weights_replayed=True,labels="adaptation only for threshold choice"))
