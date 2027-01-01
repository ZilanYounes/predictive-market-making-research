import unittest
import numpy as np
from making.publication import batch_replay,scalar_amount,resting_fill_evidence
from making.extension import weighted_metrics
from making.data import USD_SCALE,SECOND
class PublicationTests(unittest.TestCase):
 def setUp(self):
  S=USD_SCALE; self.q={'local':np.array([-2,50000,10*SECOND-2,10*SECOND+50000]),'valid':np.ones(4,bool),'bid_price':np.array([99,99,99,99])*S,'ask_price':np.array([101,101,101,101])*S,'bid_amount':np.array([1,1,1,1])*S,'ask_amount':np.array([2,2,2,2])*S}
  self.d={'t':np.array([0,10*SECOND]),'bid':np.array([99,99])*S,'ask':np.array([101,101])*S,'mid_twice':np.array([200,200])*S,'references':{5:np.array([202,198])*S},'keep':np.ones(2,bool)}
  self.tr={'local':np.array([100000,100001,200000,300000,400000,5*SECOND,10*SECOND+200000]),'price':np.array([98,99,99,98,98,98,102])*S,'amount':np.array([1,.6,.7,.2,10,10,.5])*S,'taker_side':np.array([-1,-1,-1,-1,1,-1,1])}
  self.tr['amount']=np.rint(self.tr['amount']).astype(np.int64)
 def test_valid_trade_windows_and_queue(self):
  r=batch_replay(self.q,self.tr,self.d)
  self.assertAlmostEqual(r['strict']['amount'][0,0],.2)
  self.assertAlmostEqual(r['touch']['amount'][0,0],1.)
  self.assertAlmostEqual(r['displayed_queue']['amount'][0,0],.5)
  self.assertAlmostEqual(r['quarter']['amount'][0,0],.05)
  self.assertAlmostEqual(r['strict']['amount'][1,1],.5)
 def test_fee_propagates(self):
  for fee in (0.,1.5,3.):
   r=batch_replay(self.q,self.tr,self.d,fee=fee)['strict']; w=np.full((2,2),.5); a=weighted_metrics(r,w,self.d['keep']); self.assertAlmostEqual(a['net'],a['gross']-fee*a['exposure'])
 def test_scalar_and_vector(self):
  for delay in (100,500):
   for mode,r in batch_replay(self.q,self.tr,self.d,delay).items():
    for i in range(2):
     for c in range(2): self.assertAlmostEqual(r['amount'][i,c],scalar_amount(self.q,self.tr,self.d,i,c,delay,mode))
 def test_aggressor_guard(self):
  self.assertFalse(resting_fill_evidence(99,101,True)); self.assertFalse(resting_fill_evidence(99,99,False)); self.assertTrue(resting_fill_evidence(99,99,True))
 def test_off_touch_queue_does_not_assume_zero_ahead(self):
  self.q['bid_price'][1]=100*USD_SCALE
  r=batch_replay(self.q,self.tr,self.d); self.assertAlmostEqual(r['displayed_queue']['amount'][0,0],r['strict']['amount'][0,0])
 def test_marketability_rejected(self):
  self.q['ask_price'][1]=99*USD_SCALE
  r=batch_replay(self.q,self.tr,self.d); self.assertEqual(r['touch']['amount'][0,0],0.)

class ObservedIdentityTests(unittest.TestCase):
 def test_anonymous_touch_can_credit_another_resting_order(self):
  from making.observed_identity import diagnosis
  # Actual order 11 joins an existing bid, another order 9 fills, then 11 cancels.
  # Terminal event E is included only when a visible execution, not a cancellation.
  d=np.array([[34200*SECOND*1000,1,9,10,99,1],[34200*SECOND*1000+1000,1,11,4,99,1],[34200*SECOND*1000+2000,4,9,5,99,1],[34200*SECOND*1000+3000,3,11,4,99,1],[34210*SECOND*1000,1,12,1,99,1]],dtype=np.int64)
  b=np.zeros((len(d),40),dtype=np.int64); b[:,:4]=[[101,10,99,10],[101,10,99,14],[101,10,99,9],[101,10,99,5],[101,10,99,6]]
  z=diagnosis(d,b); self.assertEqual(z['orders'],1); self.assertEqual(z['linked_fill_shares'],0); self.assertEqual(z['proxies']['touch']['false_positives'],1); self.assertEqual(z['proxies']['displayed_queue']['false_positives'],0)
if __name__=='__main__':unittest.main()
