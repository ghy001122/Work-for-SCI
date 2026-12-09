"""Six fold-0 checks required before a training arm can enter the V100 queue."""
import json
from pathlib import Path
import torch
from specbridge_v2.scoring import write_json
from . import cand_smoke, train_smoke, external, classic


def check(bundle,run,device):
    if not json.loads((run/"anchors/ANCHORS_PASS.json").read_text())["passed"]:
        raise RuntimeError("Archived anchors have not been replayed successfully")
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    assert str(device).startswith("cuda") and "V100" in torch.cuda.get_device_name(device)
    result={}
    geometry=cand_smoke.run(bundle,run/"asset_cache",2026)
    write_json(run/"smoke/geometry.json",geometry)
    model=train_smoke.model_smoke(bundle,run,device)
    write_json(run/"smoke/action_models_v100.json",model)
    result["1_workpoints_and_score_side_isolation"]={b:model[b] for b in ["S0p_B10","S4_B10"]}
    result["2_adjust_and_identity"]=geometry["adjust_max_abs_error"]
    result["3_legal_full_spectrum_combinations"]=geometry["official_full_render_triple_counts_mse"]
    result["4_features_and_gradients"]=model
    result["5_profiles_classics_and_timing"]={"geometry":geometry,"classics":classic.classic_smoke(bundle,device)}
    result["6_external_blind_and_placzek"]=external.smoke()
    write_json(run/"smoke/SIX_PASS.json",dict(device=torch.cuda.get_device_name(device),passed=True,checks=result))
    return result
