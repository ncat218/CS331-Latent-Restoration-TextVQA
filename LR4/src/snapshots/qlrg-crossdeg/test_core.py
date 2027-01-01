"""CPU checks for statistically meaningful pairing and safe experimental scope."""
import tempfile
import unittest
from pathlib import Path

from core import (BUDGETS, CONDITIONS, LAYOUTS, arm, bind, bootstrap, cohort,
                  degrade, padded_box, schedule, summarize, validate_rows)


class DesignTests(unittest.TestCase):
    def images(self,n=4,prefix="train"):
        return [dict(image_id=f"{prefix}{i}",image_sha256=f"hash{prefix}{i}",
                     questions=[dict(question_id=f"q{prefix}{i}")]) for i in range(n)]

    def test_train_cohort_is_images_and_disjoint_by_hash(self):
        ms={"train_inner":{"images":self.images()},"val_inner":{"images":self.images(1,"dev")},
            "official_val":{"images":self.images(1,"val")}}
        self.assertEqual(len(cohort(ms,3,42)),3)
        self.assertEqual(cohort(ms,3,42),cohort(ms,3,42))
        ms['official_val']['images'][0]['image_sha256']='hashtrain0'
        with self.assertRaises(ValueError):cohort(ms,4,42)

    def test_pixel_protocol_and_box_padding(self):
        from PIL import Image,ImageFilter
        im=Image.new('RGB',(35,27),(220,40,10))
        self.assertEqual(degrade(im,"BLUR").tobytes(),im.filter(ImageFilter.GaussianBlur(2)).tobytes())
        expected=im.resize((8,6),Image.Resampling.BICUBIC).resize(im.size,Image.Resampling.BICUBIC)
        self.assertEqual(degrade(im,"LR4").tobytes(),expected.tobytes())
        self.assertEqual(padded_box([10,10,20,20],(40,40)),[8,8,22,22])
        with self.assertRaises(ValueError):padded_box([10,10,60,20],(40,40))

    def test_resume_binding_and_sparse_saves(self):
        self.assertEqual(schedule(800),{160,320,480,640,800})
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'bind.json'
            bind(f,{'domain':'LR4'});bind(f,{'domain':'LR4'})
            with self.assertRaises(ValueError):bind(f,{'domain':'BLUR'})

    def rows(self):
        images=self.images(2)
        rows=[]
        for m in ('A0','S1b_11305'):
            for im in images:
                for c in CONDITIONS:
                    for b in BUDGETS:
                        for l in LAYOUTS:
                            rows.append(dict(arm=arm(m,c,b,l),model=m,image_id=im['image_id'],
                                             question_id=im['questions'][0]['question_id'],score=0.3 if m=='A0' else .6,
                                             condition=c,budget=b,layout=l,view_tokens=[576] if l=='full' else [288,288],
                                             restored_views=[] if m=='A0' else ['full'],fallback=False))
        return images,rows

    def test_pairing_cannot_silently_drop_missing_questions(self):
        images,rows=self.rows()
        validate_rows(rows,images,('A0','S1b_11305'))
        with self.assertRaises(ValueError):validate_rows(rows[:-1],images,('A0','S1b_11305'))
        with self.assertRaises(ValueError):validate_rows(rows+[rows[0]],images,('A0','S1b_11305'))
        rows[-1]['restored_views']=['full','crop']
        with self.assertRaises(ValueError):validate_rows(rows,images,('A0','S1b_11305'))

    def test_bootstrap_clusters_images_not_questions(self):
        # One image has 3 correlated +1 values, another has one -1.
        result=bootstrap([1,1,1,-1],['a','a','a','b'],2000,42)
        self.assertAlmostEqual(result['mean'],.5)
        self.assertEqual(result['ci_low'],-1)
        self.assertEqual(result['ci_high'],1)
        images,rows=self.rows()
        report=summarize(rows,images,('A0','S1b_11305'))
        comparison=next(r for r in report['comparisons'] if r['target'].startswith('S1b') and r['reference'].startswith('A0'))
        self.assertAlmostEqual(comparison['delta_pp']['mean'],30)


if __name__=='__main__':unittest.main()
