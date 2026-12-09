"""Single-donor masked transport and conditional residual peak rendering."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from specbridgex.shared import DualIREncoder, ShiftKernelHead


class Editor(nn.Module):
    def __init__(self,birth="off"):
        super().__init__()
        self.encoder=DualIREncoder()
        self.shift_head=ShiftKernelHead()
        self.peak_graph=nn.Sequential(nn.Linear(38,32),nn.GELU(),nn.Linear(32,32))
        self.gain_head=nn.Linear(32,1)
        self.keep_head=nn.Linear(32,1)
        nn.init.zeros_(self.gain_head.weight)
        nn.init.constant_(self.gain_head.bias, math.log(2.))
        self.birth=birth
        self.ablation=None
        self.register_buffer("ir_dict",torch.zeros(16,1814))
        self.register_buffer("atoms",torch.zeros(48,4))
        self.register_buffer("lipschitz",torch.tensor(1.))
        self.register_buffer("axis",torch.arange(180.,1430.,2.))
        self.register_buffer("factor",torch.arange(16).repeat_interleave(3))
        self.register_buffer("ir_scale",torch.ones(16))
        self.register_buffer("height_scale",torch.tensor(.3))
        self.step_logit=nn.Parameter(torch.tensor(0.))
        self.shrink=nn.Parameter(torch.tensor(-4.))
        self.birth_head=nn.Sequential(nn.Linear(37,32),nn.GELU(),nn.Linear(32,2))

    @torch.no_grad()
    def set_dictionary(self,w,atoms,scale):
        w=w[:16]
        norm=torch.linalg.vector_norm(w,dim=1).clamp_min(1e-6)
        self.ir_dict.copy_(w/norm[:,None])
        self.ir_scale.copy_(norm)
        self.lipschitz.copy_(torch.linalg.matrix_norm(self.ir_dict,ord=2).square().clamp_min(1e-6))
        self.atoms.copy_(atoms)
        self.height_scale.fill_(max(float(scale),.01))

    def activations(self,x,m):
        d=self.ir_dict
        if self.birth=="lista":
            code=x.new_zeros(len(x),16)
            step=self.step_logit.sigmoid()/(self.lipschitz+1e-7)
            for _ in range(4):
                grad=((x-code@d)*m)@d.T
                code=F.relu(code+step*(grad-F.softplus(self.shrink)))
        else:
            pos=(x*m)@d.T
            code=pos.clamp_min(.001)
            for _ in range(4):
                code=code*pos/(((code@d)*m)@d.T+1e-6)
        return code/self.ir_scale[None,:]

    def peak_context(self,q,weights=None):
        common=q["m"] & q["dm"]
        query=self.encoder(q["x"],q["m"],derivative_observed=common)
        donor=self.encoder(q["dx"],q["dm"],derivative_observed=common)
        valid=q["valid"].bool()
        return self.shift_head.peak_features(query,donor,q["centres"],valid,
                                              frozen_weights=weights,return_weights=True)

    def forward(self,q,*,edit="full",fusion=0.,b=None,enable_birth=True,fill=True,frozen_attention=None):
        valid=q["valid"].bool()
        diff,attention=self.peak_context(q,frozen_attention)
        message=diff+self.peak_graph(torch.cat((diff,q["features"]),dim=-1))
        logits=self.keep_head(message).squeeze(-1)
        gain=1.5*self.gain_head(message).squeeze(-1).sigmoid()
        kernel,delta=self.shift_head(message,valid,mode="conditional")
        if edit in ("gain","identity") or self.ablation=="remove_shift":
            kernel=torch.zeros_like(kernel)
            kernel[...,4]=1.
            delta=torch.zeros_like(delta)
        if edit=="identity" or self.ablation=="remove_gain":
            gain=torch.ones_like(gain)
        parts=q["parts"]
        moved=torch.zeros_like(parts)
        index=torch.arange(parts.shape[-1],device=parts.device,dtype=parts.dtype)
        for k in range(9):
            dest=q["shift"][:,k,None].long().expand_as(parts)
            moved=moved.scatter_add(2,dest,parts*kernel[:,:,k,None])
        mass=parts.sum(2)
        actual_shift=((moved-parts)*index).sum(2)*2/mass.clamp_min(1e-8)
        amix=1.-fusion
        base=(q["residue"]+(q["fill"] if fill else 0))*amix
        if fusion:
            if b is None:
                raise ValueError("B fusion requested without a legal fold-specific B")
            base=base+fusion*b
        components=moved*gain[:,:,None]*amix
        cm=q["centres"]+actual_shift
        # A disabled head exports a fixed-size all-invalid event set.
        n=len(base)
        bp=base.new_zeros(n,48)
        bm=base.new_zeros(n,48,625)
        height=torch.zeros_like(bp)
        bc=self.atoms[:,0].expand(n,-1)
        width=self.atoms[:,2].expand(n,-1)
        bv=torch.zeros_like(bp,dtype=torch.bool)
        if self.birth!="off" and enable_birth:
            iq=self.encoder(q["x"],q["m"])
            summary=(iq.tokens*iq.valid[:,:,None]).sum(1)/iq.valid.sum(1,keepdim=True).clamp_min(1)
            code=self.activations(q["x"],q["m"])
            donor_spectrum=(components.sum(1)+base).detach()
            bins=((bc-180.)/2).round().long().clamp(0,624)
            local=donor_spectrum.gather(1,bins)
            descriptors=torch.stack((code[:,self.factor],(bc-180)/1248,width/40.,
                                     self.atoms[:,1].expand(n,-1).log1p(),local),dim=-1)
            logp,logh=self.birth_head(torch.cat((summary[:,None].expand(-1,48,-1),descriptors),dim=-1)).unbind(-1)
            bp=logp.sigmoid()
            height=self.height_scale*F.softplus(logh)
            bv=self.atoms[:,3].bool().expand(n,-1)
            gaussian=torch.exp(-.5*((self.axis-bc[:,:,None])/(width[:,:,None].clamp_min(2.)/2.35482)).square())
            bm=gaussian/gaussian.amax(2,keepdim=True).clamp_min(1e-8)*height[:,:,None]*bv[:,:,None]
        out=dict(base=base,donor_parts=components,donor_prob=logits.sigmoid(),donor_cm=cm,
                 donor_valid=valid,birth_parts=bm,birth_prob=bp,birth_cm=bc,birth_valid=bv,
                 original_parts=parts*amix,gain=gain,area=2*mass,shift_cm=delta,shift_kernel=kernel,effective_shift=actual_shift,
                 birth_height=height,birth_width=width,birth_utility=torch.where(bv,2*bp-1,torch.zeros_like(bp)),
                 donor_utility=2*logits.sigmoid()-1,peak_attention=attention,donor_coverage=q["coverage"],deployment_support=q["support"],
                 donor_id_index=q["donor_index"],amplitude=q["amplitude"],keep_logits=logits)
        # Event BCE supplies the gate gradient. Heights are conditional on admission
        # and remain unscaled in training, in calibration and at final release.
        admitted=(bv & (bp>=.5)).to(bm.dtype)
        out["training_spectrum"]=base+components.sum(1)+(bm*admitted[:,:,None]).sum(1)
        return out
