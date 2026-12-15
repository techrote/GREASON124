import unittest

import torch
from train import metrics, pair_terms


class ObjectiveTests(unittest.TestCase):
    def test_confident_proof_and_invariance(self):
        z = torch.tensor([[[8.,0.,0.,0.],[8.,0.,0.,0.],[0.,8.,0.,0.],[0.,8.,0.,0.]]])
        gold = torch.tensor([[0,0,1,1]])
        flip,hold = pair_terms(z,gold,1.)
        self.assertEqual(flip.item(),0.)
        self.assertEqual(hold.item(),0.)
        self.assertEqual(metrics([0,0,1,1],[0,0,1,1],[0,1,0,1])["quartet"],1.)

    def test_shortcut_has_wrong_gradient_and_zero_strict_success(self):
        z = torch.tensor([[[6.,0.,0.,0.],[0.,6.,0.,0.],[6.,0.,0.,0.],[0.,6.,0.,0.]]],requires_grad=True)
        gold = torch.tensor([[0,0,1,1]])
        flip,hold = pair_terms(z,gold,1.)
        self.assertGreater(flip.item(),0.)
        self.assertGreater(hold.item(),0.)
        (flip+hold).backward()
        self.assertLess(z.grad[0,1,0].item(),0.)
        self.assertLess(z.grad[0,2,1].item(),0.)
        score = metrics([0,1,0,1],[0,0,1,1],[0,1,0,1])
        self.assertEqual(score["accuracy"],.5)
        for key in ("strict_flip","strict_hold","quartet","cue_conflict"):
            self.assertEqual(score[key],0.)


if __name__=="__main__":
    unittest.main()
