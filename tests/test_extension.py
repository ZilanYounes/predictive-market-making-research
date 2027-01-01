import unittest
from decimal import Decimal
import numpy as np
from making.extension import exact_blocks, replay_cash, weighted_metrics, side_x, model_values
from making.lobster import ns, NS, analyse, summarize
from making.level4 import DocumentedBook, Order
from making.data import SECOND as S, USD_SCALE as P

class ExtensionTests(unittest.TestCase):
    def test_exact_circular_bootstrap_constant(self):
        r=exact_blocks([.1]*6)
        np.testing.assert_allclose(r['interval'],[.1,.1])
        self.assertEqual(r['signflip_p'],2/64)
        self.assertEqual(r['days_positive'],6)
    def test_exact_blocks_zero_and_antisymmetry(self):
        self.assertEqual(exact_blocks([0]*6)['signflip_p'],1.)
        a=exact_blocks([1,2,-3,4,0,2]); b=exact_blocks([-1,-2,3,-4,0,-2])
        np.testing.assert_allclose(a['interval'],[-b['interval'][1],-b['interval'][0]])
        self.assertAlmostEqual(a['signflip_p'],b['signflip_p'])
    def test_fixed_notional_replay_and_accounting(self):
        q=dict(local=np.array([0,S,3*S,6*S]),bid_price=np.array([99,99,100,103])*P,ask_price=np.array([101,101,102,105])*P,valid=np.ones(4,bool))
        t=dict(local=np.array([S,2*S,2*S+1,2*S+2,6*S]),price=np.array([98,99,98,98,98])*P,amount=np.array([2*P,2*P,P//2,2*P,P]),taker_side=np.array([-1,-1,-1,1,-1]))
        d=dict(t=np.array([S]),bid=np.array([99*P]),ask=np.array([101*P]),mid_twice=np.array([200*P]),keep=np.array([True]),references={5:np.array([202*P])})
        r=replay_cash(q,t,d,latency=0)
        self.assertAlmostEqual(r['qty'][0],1.)
        self.assertAlmostEqual(r['amount'][0,0],.5)
        self.assertAlmostEqual(r['gross'][0,0],100.)
        self.assertAlmostEqual(r['exposure'][0,0],.495)
        self.assertAlmostEqual(r['net'][0,0],100.-1.5*.495)
        self.assertEqual(weighted_metrics(r,np.zeros((1,2)),d['keep'])['net'],0.)
        x=replay_cash(q,t,d,latency=0,participation=.25,touch=True)
        self.assertAlmostEqual(x['share'][0,0],.625)
    def test_side_features(self):
        a=side_x(np.array([[.25,2.,4.,.1]]))
        np.testing.assert_allclose(a[0,0],[.25,2,4,.1,1])
        np.testing.assert_allclose(a[0,1],[-.25,2,4,.1,-1])
    def test_second_moment_bounds(self):
        class Model:
            def __init__(self,val):self.val=val
            def predict(self,x): return np.ones(len(x))*self.val
            def predict_proba(self,x):return np.tile([.5,.5],(len(x),1))
        m=dict(prob=Model(.5),cond=Model(-1),frac=Model(.7),second=Model(.1),direct=Model(-1))
        z,mu,d,p,m2=model_values(m,np.ones((3,4)))
        np.testing.assert_allclose(z,-.5)
        np.testing.assert_allclose(mu,.35)
        np.testing.assert_allclose(m2,.245)
        m['second']=Model(1.)
        np.testing.assert_allclose(model_values(m,np.ones((3,4)))[4],.35)
    def test_crossed_delta_invalidates_book(self):
        b=DocumentedBook(); D=Decimal
        b.seed(0,[Order(1,1,D(100),D(1)),Order(2,-1,D(101),D(1))],provider_checkpoint_verified=True)
        with self.assertRaisesRegex(ValueError,'Crossed'):
            b.apply(1,'add',Order(3,1,D(101),D(1)))
        with self.assertRaises(RuntimeError): b.best()
    def test_wrong_removal_invalidates_book(self):
        b=DocumentedBook(); D=Decimal
        b.seed(0,[Order(1,1,D(100),D(1))],provider_checkpoint_verified=True)
        with self.assertRaises(ValueError): b.apply(1,'remove',Order(1,-1,D(100),D(1)))
        with self.assertRaises(RuntimeError): b.best()

class ObservedOrderTests(unittest.TestCase):
    def fixture(self):
        data=np.array([[34200*NS,1,1,5,10000,1],[34201*NS,1,2,10,10000,1],
                       [34202*NS,4,2,4,10000,1],[34203*NS,3,2,6,10000,1],
                       [34212*NS,5,0,1,10100,-1]],np.int64)
        book=np.zeros((5,40),np.int64)
        book[:,:4]=np.array([[10100,5,10000,5],[10100,5,10000,15],[10100,5,10000,11],[10100,5,10000,5],[10100,5,10000,5]])
        return data,book
    def test_rounding_and_timestamp(self):
        self.assertEqual(ns('1.000000001'),NS+1)
        self.assertEqual(ns('1.000000001500000'),NS+2)
        self.assertEqual(ns('1.0000000025'),NS+2)
        self.assertEqual(ns('1.9999999999'),2*NS)
    def test_partial_execution_and_cancel(self):
        data,b=self.fixture(); rows,diag=analyse(data,b)
        self.assertEqual(len(rows),1)
        self.assertEqual((rows[0]['fill'],rows[0]['cancel'],rows[0]['remain']),(4,6,0))
        self.assertFalse(rows[0]['censored'])
        self.assertEqual(rows[0]['first'],'fill')
        v=summarize(rows); self.assertEqual(v['fill_prob_lower'],1.)
        self.assertEqual(v['fraction_fill_lower'],.4)
        self.assertEqual(v['linked_markout_bps'],50.)
    def test_visibility_censor_bounds(self):
        d,b=self.fixture();b[1,2]=9900
        rows,_=analyse(d,b);v=summarize(rows)
        self.assertEqual(v['censored'],1)
        self.assertEqual(v['fill_prob_lower'],0.)
        self.assertEqual(v['fill_prob_upper'],1.)
        self.assertEqual(v['fraction_fill_upper'],1.)
    def test_hidden_print_cannot_fill_order(self):
        d,b=self.fixture();d[2,1]=5;d[3,1]=5
        b[2,3]=15;b[3,3]=15
        rows,_=analyse(d,b)
        self.assertEqual(rows[0]['fill'],0)
        self.assertEqual(rows[0]['first'],'none')

if __name__=='__main__':unittest.main()
