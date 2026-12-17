import unittest
import torch
if __package__:
    from .controls import OFFSETS, SimpleArbiter, choose_training_policy, apply_policy
    from .budget_dp import Panel,SEEDS,CONDITIONS
else:
    from controls import OFFSETS, SimpleArbiter, choose_training_policy, apply_policy
    from budget_dp import Panel,SEEDS,CONDITIONS

class TestMatchedMenu(unittest.TestCase):
    def test_fit_and_pick(self):
        mask=torch.tensor([[1,1,1,0,0]]*5,dtype=torch.bool)
        panel=Panel(["s"]*5,["id"]*5,CONDITIONS,[1]*5,[[0,0,1,0,0]]*5,[[0,1,0,0,0]]*5,
                    [[0]*5]*5,mask,roster={"id":"s"})
        c,t,a=torch.ones(5,1),torch.ones(5,1),torch.ones(5,3,1)
        a[:,1:]=float("nan")
        model=SimpleArbiter(1,1,1)
        r=model(c,t,a,mask)
        panel.objective(r.logits,torch.zeros(3)).loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        raw={i:torch.tensor([[0.,-.6,-.1,12.,12.]]*5) for i in SEEDS}
        weak=torch.zeros(5,dtype=torch.bool)
        name,trace=choose_training_policy(panel,raw,weak)
        self.assertEqual(name,"gain")
        self.assertEqual(len(trace),len(OFFSETS))
        self.assertTrue((apply_policy(raw,mask,weak,name)==2).all())
        self.assertTrue((apply_policy(raw,mask,weak,"direct")==0).all())

if __name__=="__main__":
    unittest.main()

