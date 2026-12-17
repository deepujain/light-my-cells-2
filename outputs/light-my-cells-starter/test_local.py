"""Fast host tests. Run python -m unittest -v test_local before packaging."""
import random
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch
from learn import Net, batches, loss, training_rows
from widen import widen
from confirm import summarize
from runtime import scale, tiled, calibrate, geometry, resolution_tags
from score import metrics, rank


class TiledInference(unittest.TestCase):
    def test_microscope_units(self):
        spatial={'PhysicalSizeX':'0.25','PhysicalSizeY':'500','PhysicalSizeYUnit':'nm'}
        tags=resolution_tags(spatial,None)
        self.assertEqual(tags['resolutionunit'],'CENTIMETER')
        np.testing.assert_allclose(tags['resolution'],[40000,20000])

    def test_tiff_resolution_fallback(self):
        from types import SimpleNamespace
        page=SimpleNamespace(tags={k:SimpleNamespace(value=v) for k,v in
                             [('ResolutionUnit',2),('XResolution',(254,1)),('YResolution',(508,1))]})
        tags=resolution_tags({},page)
        self.assertEqual(tags['resolutionunit'],'CENTIMETER')
        np.testing.assert_allclose(tags['resolution'],[100,200])

    def test_partial_tiles(self):
        for h,w in [(2,2),(33,68),(384,384),(385,641),(769,777)]:
            with self.subTest(shape=(h,w)):
                a=np.random.default_rng(8).random((h,w),dtype=np.float32)
                def copies(x):
                    return np.broadcast_to(x,(x.shape[0],4,*x.shape[2:]))
                result=tiled(copies,a,batch=2,flip=True,powers=[1,2,1,1])
                np.testing.assert_allclose(result,np.stack([a,a*a,a,a]),atol=1e-7)

    def test_adaptive_coverage(self):
        for n in range(2,8193):
            y,x=geometry((n,8194-n),864,128,True)
            for length,core in [(n,y),(8194-n,x)]:
                self.assertEqual(core%16,0)
                self.assertTrue(16<=core<=608)
                self.assertEqual((length+core-1)//core,(length+607)//608)
        for shape in [(2,2),(609,608),(1217,223),(881,1041)]:
            x=np.random.default_rng(22).random(shape,dtype=np.float32)
            y=tiled(lambda a:np.repeat(a,4,axis=1),x,tile=864,adaptive=True,flip=True,batch=3)
            np.testing.assert_array_equal(y,np.repeat(x[None],4,axis=0))
        for tile,halo in [(640,124),(644,128),(256,128)]:
            with self.assertRaises(ValueError):
                geometry((1024,1024),tile,halo,True)

    def test_reject_bad_data(self):
        np.testing.assert_array_equal(scale(np.full((8,8),111)),np.zeros((8,8)))
        for x in (np.ones((2,2,2)),np.full((10,8),np.inf),np.zeros((4,1))):
            with self.assertRaises(ValueError):
                scale(x)
        for fn in [lambda x:x,lambda x:np.full((1,4,640,640),np.nan)]:
            with self.assertRaises(ValueError):
                tiled(fn,np.ones((30,40)))
        with self.assertRaises(ValueError):
            calibrate(np.ones((4,4,4)),[1,0,1,1])


class Training(unittest.TestCase):
    def test_widening_preserves_signal(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(21)
            model=Net(8,True).eval()
            wider=widen(model,12,17)
            x=torch.rand(2,1,48,64)
            with torch.no_grad():
                torch.testing.assert_close(wider(x),model(x),rtol=1e-5,atol=1e-5)
            self.assertFalse(torch.equal(wider.down[0].weight[:,0],wider.down[0].weight[:,1]))

    def test_extra_plane_must_belong_to_training(self):
        known=[dict(study='01',field='1')]
        with patch('learn.read',return_value=known):
            with self.assertRaises(ValueError):
                training_rows(Path('fields'),['01'],['02'])
        with patch('learn.read',side_effect=[known,[dict(study='01',field='2')]]):
            with self.assertRaises(ValueError):
                training_rows(Path('fields'),['01'],['01'])

    def test_multiscale_alignment(self):
        a=np.random.default_rng(2).random((5,64,64),dtype=np.float32)
        a[3]=a[2]
        rows=[dict(data=a,modality='bf',mask=[1]*4)]
        gen=batches(rows,2,32,random.Random(6),True,True)
        for _ in range(10):
            batch,_=next(gen)
            self.assertEqual(tuple(batch.shape),(2,5,32,32))
            self.assertTrue(torch.equal(batch[:,2],batch[:,3]))

    def test_mask(self):
        pred=torch.rand(2,4,16,16,requires_grad=True)
        target=torch.rand_like(pred)
        mask=torch.tensor([[0.,1,0,1],[1.,0,1,0]])
        for mode in ['mae','mixed']:
            value=loss(pred,target,mask,mode)
            grad,=torch.autograd.grad(value,pred)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertTrue((grad[mask==0]==0).all())
            self.assertTrue((grad[mask==1].abs().sum((-1,-2))>0).all())

    def test_sampler(self):
        rows=[dict(data=np.full((5,9,9),i,dtype=np.float32),modality=m,mask=[1]*4)
              for i,m in enumerate(['bf']*12+['pc','dic'])]
        x,_=next(batches(rows,900,8,random.Random(42),True))
        self.assertEqual(tuple(x.shape),(900,5,8,8))
        indexes=x[:,1,0,0]
        for each in [indexes<12,indexes==12,indexes==13]:
            self.assertTrue(250 < each.sum().item() < 350)


class Scoring(unittest.TestCase):
    def test_reject_confirmation_mismatch(self):
        frozen=dict(models={'a':'hash1','b':'hash2'},fields=['field'])
        plan=dict(studies=['01'],count=1,baseline=dict(tiling=dict(powers=[1]*4)))
        report=dict(weights_sha256=frozen['models'],powers=[1]*4,crop=0,focus_eval=None,
                    studies=['01'],images={'a-cal':[dict(id='field',study='01')],
                                         'b-cal':[dict(id='wrong',study='01')]})
        with self.assertRaisesRegex(ValueError,'Fields changed'):
            summarize(plan,frozen,report)

    def test_perfect_predictions(self):
        x=np.arange(32*32).reshape(32,32)
        exact={}
        reversed_image={}
        for channel in ['actin','tubulin','nucleus','mitochondria']:
            exact.update(metrics(x,x,channel))
            reversed_image.update(metrics(x,x[::-1],channel))
        result=rank({'perfect':exact,'reversed':reversed_image})
        self.assertEqual(len(exact),14)
        self.assertEqual(result['perfect']['mean_position'],1.)
        self.assertEqual(result['reversed']['mean_position'],2.)


if __name__=='__main__':
    unittest.main()
