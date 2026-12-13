import unittest
import importlib.util


@unittest.skipUnless(importlib.util.find_spec("torch") and
                     importlib.util.find_spec("transformers"), "需要安装模型依赖")
class TestQwen3(unittest.TestCase):
    def test_reference(self):
        from miniinfer.check_qwen3 import check
        check()

    def test_norm_and_rotation(self):
        import torch
        from miniinfer.qwen3 import RMSNorm, rotate, rope_table
        x = torch.tensor([[3., 4.], [0., 0.]])
        y = RMSNorm(2, 1e-6)(x)
        torch.testing.assert_close(y, x / (12.5 ** 0.5))
        t = rope_table(2, 2, 10000, x.device, x.dtype)
        z = rotate(x.flip(0), *t)
        torch.testing.assert_close(z.norm(dim=-1), torch.tensor([0., 5.]))
