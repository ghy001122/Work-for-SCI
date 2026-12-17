"""Synthetic full-size test for nested quotas, ties, priority and score replay."""
import tempfile
from pathlib import Path
import triage_score as app
from triage_score import d, v, scoring as s, np

def test(folder):
    d.test()
    rng=np.random.default_rng(2026)
    for sub in ['tables','scores','predictions/voi','locks/voi']:(folder/sub).mkdir(parents=True,exist_ok=True)
    d.Q=v.Q=folder/'scores'
    d.T=v.T=folder/'tables'
    app.verify.DIR=folder
    s.DRAWS=25
    ii=np.tile(np.arange(160),4)
    cc=np.repeat(np.arange(1,5),160)
    n=len(ii)
    z=dict(i=ii,c=cc,fold=ii//40,sp=(ii//40)*22+(ii%40)%22,sid=ii)
    count=np.array([[0,0,3,1,0,3,1,0],[0,2,3,0,0,3,0,0],[1,2,3,0,0,3,0,1],
                    [1,0,3,2,1,3,1,0],[2,2,3,1,1,3,0,1],[1,0,3,1,1,3,1,1]])
    ev=rng.integers(6,size=n)
    y=count[ev]
    z.update(now=y[:,:3],after=y[:,3:6],gained=y[:,6],lost=y[:,7],event=ev,ids=np.full((n,4),'synthetic'))
    def state(a):return np.where(a[:,0]>0,2,(a[:,1]>0).astype(int))
    z['before_state']=state(z['now'])
    z['after_state']=state(z['after'])
    z.update(current=rng.random(n),distance=rng.integers(0,6,size=n),few=-y[:,:2].sum(1),fixed=np.zeros(n),
             price=np.full(n,.025),df1=rng.integers(-5,5,size=n)*.1,gain=np.zeros(n),loss=np.zeros(n),
             dt=np.zeros(n),dfp=np.ones(n),axis_excess=np.zeros(n),restored_n=y[:,:2].sum(1)+1,
             states=np.full((n,3),1/3),events=np.full((n,6),1/6))
    z['triage']=z['df1']-z['price']*z['dfp']
    z['seed_priority']=np.repeat(z['triage'][:,None],3,axis=1)
    app.evidence(z)
    v.VERSION=d.VERSION
    rows,mat,alloc,pairs,detail=[[] for _ in range(5)]
    for mode in s.MODES:
        for out,values in zip((rows,mat,alloc,pairs,detail),s.by_mode(z,mode)):out.extend(values)
    assert len(s.endpoints(rows,pairs))==12
    for file,values in [(d.T/'voi.csv',rows),(d.T/'voi_paired.csv',pairs),(d.Q/'voi_allocation.csv',alloc)]:
        d.write(file,values)
    app.verify.run()

if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=d.R/'logs') as work:
        test(Path(work))
