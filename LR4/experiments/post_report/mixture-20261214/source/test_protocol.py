import unittest
from pathlib import Path
import tempfile
import importlib.util
import numpy as np
from support import (MIX_CONDITIONS,bind,bootstrap,degrade,holm,mix_plan,random_mask,read,sparse_saves,validate_predictions)


def sampler(records,epochs,seed,fraction):
    # Mimic repeated questions with one CLEAN image per epoch, and retain answer identity.
    for epoch in range(epochs):
        for i,im in enumerate(records):
            for q in im['questions']:yield im,q,'CLEAN' if i==epoch%len(records) else 'LR4',f"answer-{epoch}-{q['question_id']}"


class ProtocolTests(unittest.TestCase):
    def records(self):return [dict(image_id=f'i{i}',questions=[dict(question_id=f'q{i}a'),dict(question_id=f'q{i}b')]) for i in range(8)]
    def test_mix_preserves_samples_answers_clean_and_budget(self):
        plans={d:mix_plan(self.records(),2,42,.4,d,sampler)[0] for d in ['LR4','BLUR','MIX']}
        for domain in plans:
            self.assertEqual(len(plans[domain]),32)
            self.assertEqual([(im['image_id'],q['question_id'],a) for im,q,c,a in plans['LR4']],
                             [(im['image_id'],q['question_id'],a) for im,q,c,a in plans[domain]])
        for a,b,c in zip(plans['LR4'],plans['BLUR'],plans['MIX']):
            self.assertEqual(a[2]=='CLEAN',b[2]=='CLEAN');self.assertEqual(a[2]=='CLEAN',c[2]=='CLEAN')
        self.assertEqual({c for im,q,c,a in plans['MIX']},{'CLEAN','LR4','BLUR'})
        for epoch in range(2):
            seen={}
            for im,q,c,a in plans['MIX'][epoch*16:(epoch+1)*16]:
                self.assertEqual(seen.setdefault(im['image_id'],c),c)

    def test_random_masks_exact_count_and_same_across_conditions(self):
        for k in [0,1,19,20]:
            m=random_mask((4,5),k,42);self.assertEqual(int(m.sum()),k)
            self.assertTrue(np.array_equal(m,random_mask((4,5),k,42)))
        with self.assertRaises(ValueError):random_mask((4,5),21,42)

    def test_degradation_order_canvas_and_repeatability(self):
        from PIL import Image,ImageFilter
        rng=np.random.default_rng(42);im=Image.fromarray(rng.integers(0,256,(39,53,3),dtype=np.uint8))
        for c in MIX_CONDITIONS:
            a=degrade(im,c);b=degrade(im,c)
            self.assertEqual(a.size,im.size);self.assertEqual(a.tobytes(),b.tobytes())
        self.assertEqual(degrade(im,'BLUR2_THEN_LR4').tobytes(),degrade(im.filter(ImageFilter.GaussianBlur(2)),'LR4').tobytes())
        self.assertNotEqual(degrade(im,'BLUR2_THEN_LR4').tobytes(),degrade(degrade(im,'LR4'),'BLUR').tobytes())

    def test_ci_clusters_and_holm(self):
        r=bootstrap([1,1,1,-1],['a','a','a','b'],2000)
        self.assertAlmostEqual(r['delta_pp'],.5);self.assertEqual(r['ci_low'],-1);self.assertEqual(r['ci_high'],1)
        np.testing.assert_allclose(holm([.01,.04,.03]),[.03,.06,.06])

    def test_binding_saves_and_missing_predictions(self):
        self.assertEqual(len(sparse_saves(15565)),5);self.assertIn(15565,sparse_saves(15565))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'binding.json';bind(p,{'x':1});bind(p,{'x':1})
            with self.assertRaises(ValueError):bind(p,{'x':2})
        images=self.records()[:1];rows=[dict(arm=a,image_id='i0',question_id=q['question_id'],score=.3) for a in ['a','b'] for q in images[0]['questions']]
        validate_predictions(rows,images,['a','b'])
        with self.assertRaises(ValueError):validate_predictions(rows[:-1],images,['a','b'])
        with self.assertRaises(ValueError):validate_predictions(rows+[rows[0]],images,['a','b'])

    @unittest.skipUnless(importlib.util.find_spec('torch'),'Torch check runs in the HPC CPU preflight')
    def test_gate_location_norm_control_and_missing_annotation(self):
        import torch
        from selective import corrected
        base=torch.zeros((6,4),dtype=torch.float32)
        delta=torch.arange(1,25,dtype=torch.float32).reshape(6,4)/10
        text=np.array([[True,False,False],[False,True,False]])
        masks={'text':text,'nontext':~text};meta=dict(mask_valid=True,text_fraction=2/6)
        a,st=corrected(base,delta,'text',masks,meta)
        b,sb=corrected(base,delta,'constant_norm',masks,meta)
        self.assertTrue(torch.equal(a[~torch.from_numpy(text.reshape(-1))],base[~torch.from_numpy(text.reshape(-1))]))
        self.assertAlmostEqual(float(a.norm()),float(b.norm()),places=5)
        c,_=corrected(base,delta,'text',masks,{**meta,'mask_valid':False})
        self.assertTrue(torch.equal(c,delta))


if __name__=='__main__':unittest.main()
