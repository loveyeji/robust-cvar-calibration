import unittest
import numpy as np
from decision import solve, diagnostics, select, population_cvar, recommend, ridge
from study import settings, masses, market


class TestDecision(unittest.TestCase):
    X = -np.array([[0.,5.],[2.,5.],[6.,5.]])/100
    p = np.array([.5,.25,.25])

    def test_hand_example(self):
        w,v = solve(self.X,self.p,.5)
        np.testing.assert_allclose(w,[1,0],atol=1e-5)
        self.assertAlmostEqual(v,.04)
        self.assertAlmostEqual(population_cvar(w,self.X,np.array([.5,.1,.4]),.5),.052)

    def test_dual(self):
        # One asset, one observed loss 0, unseen loss 10%. At alpha=.5,
        # move mass m to stress: max .2m - (.01m)^2/(2 eta), m*=.2.
        X = np.array([[0.],[-.1]])
        p = np.array([1.,0.])
        self.assertAlmostEqual(solve(X,p,.5,1e-4)[1],.02,places=6)
        self.assertAlmostEqual(solve(X,p,.5,radius=.002)[1],.04,places=6)
        self.assertAlmostEqual(solve(X,p,.5)[1],0.,places=6)

    def test_bootstrap(self):
        class Samples:
            def multinomial(self,n,p,b):
                return np.array([[1,1,2],[2,2,0],[2,1,1]])
        z = diagnostics(self.X,self.p,4,.5,3,Samples(),np.array([1.,0.]))
        np.testing.assert_allclose([z[6]*z[2],z[7],z[8]*z[2]],
                                   [.02,np.sqrt(2/3),.01/3],atol=1e-5)

    def test_rule(self):
        self.assertEqual(select([5.,-2.]),0)
        self.assertEqual(select([6.,6.]),1)
        model = ridge(np.zeros((2,9)),np.array([[8.],[8.]]),[0],1)
        bundle = dict(alpha=.5,grid=[0.,.001],D=model,bootstrap_count=3,delta=5.)
        res = recommend(self.X,self.X,bundle)
        self.assertEqual(res['eta'],.001)
        self.assertAlmostEqual(sum(res['weights']),1.)
        with self.assertRaises(ValueError):
            recommend(self.X+1,self.X,bundle)

    def test_published_model(self):
        import json
        from pathlib import Path
        from decision import GROUPS
        model = json.loads((Path(__file__).parent/'results/model.json').read_text())
        X = market(5,.07,'normal',True)
        data = X[np.arange(250)%len(X)]
        for name in GROUPS:
            ans = recommend(data,X,model,name)
            self.assertEqual(len(ans['predicted_bp']),5)
            self.assertAlmostEqual(sum(ans['weights']),1.)

    def test_design(self):
        configs = list(settings())
        self.assertEqual(len(configs),len(set(c[1:] for c in configs)))
        for _,d,n,p,loss,fam in configs:
            X = market(d,loss,fam,True)
            self.assertEqual(X.shape,(17,d))
            self.assertAlmostEqual(masses(p,len(X))[12:].sum(),p)
            self.assertEqual(len(np.unique(X,axis=0)),17)


if __name__=='__main__':
    unittest.main()
