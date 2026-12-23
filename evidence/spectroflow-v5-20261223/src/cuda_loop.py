"""Static full batches on the GPU. The first four optimizer steps are real eager steps.
Only forward and backward are captured. Prices, clipping, step and LR stay eager.
No extra optimization or model selection on timing runs.
"""
import time,os,json
import numpy as np
import torch

def train_field_cuda(model,d,lab,cfg,seed,device,mode,optimizer,scheduler,tensors,loss_fn):
    graph_on=os.environ.get('V5_CUDA_GRAPH','1')=='1'
    clock=time.perf_counter
    torch.cuda.reset_peak_memory_stats()
    start=clock()
    batches=cfg['batch']
    x=tensors(d['feed'],device); y=tensors(lab,device)
    size=len(d['s'])
    trace=[]
    params=list(model.parameters())
    stream=torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    graph=None
    completed=0
    with torch.cuda.stream(stream):
        model.train()
        idx=torch.empty(batches,dtype=torch.int64,device=device)
        def step(ids):
            a={k:v.index_select(0,ids) for k,v in x.items()}
            b={k:v.index_select(0,ids) for k,v in y.items()}
            loss=loss_fn(a,b)
            loss.backward()
            return loss.detach()
        for epoch in range(cfg['epochs']):
            losses=[];norms=[]
            order=torch.as_tensor(np.random.permutation(size),device=device,dtype=torch.long)
            for j in range(0,size,batches):
                ix=order[j:j+batches]
                optimizer.zero_grad(set_to_none=True)
                if graph_on and completed>=4 and len(ix)==batches:
                    idx.copy_(ix)
                    if graph is None:
                        graph=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph,stream=stream):
                            captured_loss=step(idx)
                        saved=[p.grad for p in params]
                    # The captured backward materializes its gradients at fixed
                    # addresses. Restore the references after eager tail batches.
                    for p,g in zip(params,saved):p.grad=g
                    graph.replay()
                    loss=captured_loss
                else:
                    loss=step(ix)
                if j==0:
                    probed={}
                    for label,part in [('route',model.net.router.fuse),('donor',model.net.adapter.g),
                         ('shift',model.shift),('field',model.net.residual),('shape',model.net.attr),('count',model.net.count),
                         ('sequence',model.net.blocks)]:
                        ns=[g.grad.detach().norm() for g in part.parameters() if g.grad is not None]
                        probed[label]=float(torch.stack(ns).norm()) if ns else None
                # One finite check per step covers both parameters and loss.
                g=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=False,foreach=True)
                if not torch.isfinite(g+loss):raise FloatingPointError('nonfinite field loss/gradient')
                optimizer.step();completed+=1
                losses.append(loss.clone());norms.append(g)
            avg=float(torch.stack(losses).double().mean())
            trace.append(avg)
            info=dict(seed=seed,epoch=epoch+1,epochs=cfg['epochs'],mode=mode,recipe=cfg['id'],examples=size,steps=completed,
                      lr=optimizer.param_groups[0]['lr'],loss=avg,norm=float(torch.stack(norms).mean()),first_batch_grad=probed,
                      seconds=clock()-start,peak_bytes=torch.cuda.max_memory_allocated(),cuda_graph=graph is not None)
            print('field_epoch',json.dumps(info,allow_nan=False),flush=True)
            scheduler.step()
    torch.cuda.current_stream().wait_stream(stream)
    return model.cpu().eval(),trace
