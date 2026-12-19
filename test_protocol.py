import tempfile
import unittest
from pathlib import Path
from full_eval import commands, SCENES
from metrics import average, pairs


class Protocol(unittest.TestCase):
    def test_scene_list(self):
        self.assertEqual(sum(map(len, SCENES.values())), 13)
        self.assertEqual(SCENES["mipnerf360"]["room"], "images_2")
        self.assertEqual(SCENES["mipnerf360"]["garden"], "images_4")

    def test_variants(self):
        def build(preset):
            return commands(Path("my data"), "images", Path("out"), preset, 101)
        train, render, score = build("reference")
        self.assertIn("--use_refinement_net", train)
        self.assertNotIn("--decode_rgb", train)
        self.assertIn("--decode_rgb", build("decoder")[0])
        self.assertNotIn("--detect_near_objects", build("baseline")[0])
        self.assertIn("--eval", train)
        self.assertIn("101", render)
        self.assertEqual(Path(score[-1]), Path("out/test/ours_101"))

    def test_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ("renders", "gt"):
                (root / sub).mkdir()
                with self.assertRaises(ValueError):
                    pairs(root)
                (root / sub / "a.png").touch()
            self.assertEqual(pairs(root), ["a.png"])

    def test_mean(self):
        rows = [dict(PSNR=x, SSIM=0.9, LPIPS=0.2) for x in (20, 30)]
        self.assertEqual(average(rows)["PSNR"], 25)

    def test_snapshot(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Install PyTorch for CPU snapshot test")
        from types import SimpleNamespace
        from inference import save_state, restore_state, predict, state_path
        from networks import RefinementUNet, AppearanceMLP
        with tempfile.TemporaryDirectory() as tmp:
            state_path(tmp, 3).parent.mkdir(parents=True)
            emb = torch.randn(2, 32)
            model = SimpleNamespace(get_xyz=torch.zeros(2, 3), active_sh_degree=0,
                                    use_neural_appearance=True, decode_rgb=True,
                                    get_appearance_embedding=lambda: emb,
                                    appearance_mlp=AppearanceMLP(input_dim=36))
            scene = SimpleNamespace(model_path=tmp, gaussians=model)
            net = RefinementUNet()
            image = torch.rand(3, 41, 51)
            net(image[None])
            expected = predict(net, image)
            self.assertTrue(net.training)
            save_state(scene, 3, net)
            restored = restore_state(scene, tmp, 3)
            self.assertFalse(restored.training)
            torch.testing.assert_close(expected, predict(restored, image))
            torch.testing.assert_close(emb, model._appearance_embedding)
