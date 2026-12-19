import unittest,tempfile
from pathlib import Path
from verify_4090 import inventory,split

class Checks(unittest.TestCase):
    def test_aggregate(self):
        from unittest.mock import patch
        from summarize_runs import summarize
        from verify_4090 import dump
        def mockverify(path,*args):
            seed=int(path.parents[2].name[-1])
            return dict(scores=dict(PSNR=20+seed+(path.name=="garden"),SSIM=.8,LPIPS=.15)),(seed,)
        with tempfile.TemporaryDirectory() as tmp, patch("summarize_runs.verify",mockverify):
            paths=[]
            scenes=["bicycle","garden"]
            for scene in scenes:
                for seed in [0,1,2]:
                    d=Path(tmp)/(scene+str(seed))
                    d.mkdir()
                    paths.append(d)
                    dump(d/"code_sha256.json",dict(test="synthetic"))
                    dump(d/"inputs_sha256.json",dict(test="synthetic"))
                    dump(d/"report.json",dict(mode="formal",steps=40000,dataset="mipnerf360",
                        scene=scene,seed=seed,status="checks passed for this scene and mode only"))
            args=("mipnerf360",scenes,[0,1,2])
            r=summarize(paths,*args)["results"]["reference"]
            self.assertEqual(r["mean"]["PSNR"],21.5)
            self.assertEqual(r["sample_sd"]["PSNR"],1)
            with self.assertRaises(ValueError):
                summarize(paths[:-1],*args)
    def test_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"bicycle/sparse/0").mkdir(parents=True)
            (root/"bicycle/images_4").mkdir()
            (root/"cfg_args").write_text("Namespace(eval=False,images='images_4')")
            (root/"point_cloud.ply").touch()
            r=inventory(root)
            self.assertEqual(r["artifacts"],["point_cloud.ply"])
            self.assertEqual(r["scenes"][0]["rgb"],["images_4"])
            self.assertFalse(r["configs"]["."]["eval"])
            (root/"cfg_args").write_text("Namespace(eval=print(42))")
            self.assertTrue(inventory(root)["errors"])

    def test_split(self):
        v=[[str(i),100,80] for i in range(9)]
        self.assertEqual(len(split(dict(train=v[1:8],test=v[::8]))),2)
        with self.assertRaises(ValueError):
            split(dict(train=v[1:],test=v[::8]))
        with self.assertRaises(ValueError):
            split(dict(train=v[:-1],test=v[-1:]))

