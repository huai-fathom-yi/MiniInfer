import importlib.util
from types import SimpleNamespace
import unittest

import torch

from miniinfer.cache import MODES, Pool, pack, unpack
from miniinfer.engine import Engine
from miniinfer.qwen3 import Qwen3


def tiny():
    torch.manual_seed(8)
    return Qwen3(SimpleNamespace(
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, hidden_size=32, intermediate_size=64, vocab_size=67,
        rms_norm_eps=1e-6, rope_theta=1000000, tie_word_embeddings=False,
        max_position_embeddings=128)).eval()


class CacheTests(unittest.TestCase):
    def test_bytes_and_error(self):
        x = torch.randn(3, 2, 8, 16, 128)
        x[0] = 0
        for bits in (4, 8):
            data, scale = pack(x, bits)
            self.assertEqual(data.nbytes * 8, x.numel() * bits)
            error = (x - unpack(data, scale, x.dtype)).abs()
            self.assertTrue((error <= scale / 2 + 1e-6).all())

    def test_adaptive_budget_and_reuse(self):
        net = tiny()
        pool = Pool(net, block=4)
        pool.budget = pool.reserve(13)
        engine = Engine(net, block=4, budget=pool.budget)
        pool = engine.pool
        for _ in range(4):
            engine.forward([0], [[1, 2, 3, 4]])
            self.assertEqual(pool.used, sum(page.nbytes for page in pool.pages.values()))
            self.assertLessEqual(pool.used, pool.budget)
        self.assertEqual(pool.histogram(), {"float": 1, "int4": 3, "int8": 0})
        self.assertTrue(pool.conversions[8] and pool.conversions[4])
        pool.release(0)
        self.assertEqual(pool.used, 0)
        self.assertFalse(pool.pages)
        engine.forward([1], [[6] * 4])
        engine.forward([1], [[7] * 4])
        self.assertEqual(pool.tables[1], [3, 2])
        out = engine.forward([1], [[5]])
        # Under a tight budget compressed pages can deviate from FP.
        self.assertTrue(torch.isfinite(out).all())

    @torch.inference_mode()
    def test_full_vs_ragged_and_reordered(self):
        net = tiny()
        engine = Engine(net, block=16, mode="float")
        for n in [15, 16, 17, 65]:
            history = [i % 67 for i in range(n)]
            for start in range(0, n, 16):
                logits = engine.forward([0], [history[start:start + 16]])
            torch.testing.assert_close(logits, net(torch.tensor([history]))[:, -1],
                                       atol=1e-5, rtol=1e-5)
            engine.forward([1], [[2, 3]])
            logits = engine.forward([1, 0], [[1], [9]])
            for actual, ids in zip(logits, [[2, 3, 1], history + [9]]):
                torch.testing.assert_close(actual, net(torch.tensor([ids]))[0, -1],
                                           atol=1e-5, rtol=1e-5)
            engine.pool.release(1)
            engine.pool.release(0)

    def test_arrivals_and_stop(self):
        net = tiny()
        engine = Engine(net, block=4, batch_size=2)
        a = engine.submit([1, 3, 5, 7, 1], 5)
        engine.step()
        b = engine.submit([3], 2, range(67))
        c = engine.submit([5, 4], 3)
        self.assertEqual(engine.step(), [b])
        self.assertEqual((b.reason, b.output), ("stop", []))
        self.assertNotIn(b.key, engine.pool.tables)
        engine.run()
        self.assertEqual(engine.max_active, 2)
        for req in (a, c):
            ids = req.prompt.copy()
            for _ in range(req.limit):
                ids.append(net(torch.tensor([ids]))[0, -1].argmax().item())
            self.assertEqual(req.output, ids[len(req.prompt):])
        self.assertEqual(engine.pool.used, 0)

    def test_admission_and_validation(self):
        net = tiny()
        for mode in MODES:
            budget = Pool(net, mode, 4).reserve(10)
            e = Engine(net, mode=mode, block=4, budget=budget)
            for prompt, limit in [([], 1), ([67], 2), ([1], 0), ([2], 13), ([3], 129)]:
                with self.assertRaises(ValueError):
                    e.submit(prompt, limit)
            reqs = [e.submit([1] * 9, 2) for _ in range(2)]
            e.run()
            self.assertEqual(e.max_active, 1)
            self.assertEqual(reqs[0].output, reqs[1].output)
            self.assertLessEqual(e.pool.peak, budget)
            self.assertEqual(e.pool.used, 0)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                         "requires CUDA + Triton")
    def test_mixed_page_kernel(self):
        # Isolate direct pointer reads, including multiple layers, non-full tails
        # and physical ID reuse. Compare with the same quantized PyTorch pages.
        from miniinfer.cache import Page, Batch
        torch.manual_seed(72)
        for dtype in [torch.float16, torch.bfloat16]:
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            pool = Pool(tiny().to("cuda", dtype), block=16)
            pool.shape = (2, 2, 2, 16, 128)
            for pid, bits in enumerate((8, 0, 4, 0)):
                page = Page(torch.randn(pool.shape, device="cuda", dtype=dtype))
                if bits:
                    page.compress(bits)
                pool.pages[pid] = page
            pool.tables = {0: [2, 0, 1], 1: [3]}
            q = torch.randn(2, 4, 1, 128, device="cuda", dtype=dtype)
            k, v = torch.randn(2, 2, 2, 1, 128, device="cuda", dtype=dtype)
            for layer in range(2):
                expected, actual = [
                    Batch(pool, [0, 1], [34, 0], 1, use_triton).attend(layer, q, k, v, 2)
                    for use_triton in (False, True)]
                torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                         "requires CUDA + Triton")
    def test_triton_ragged_decode(self):
        net = tiny().cuda()
        for mode in MODES:
            size = Pool(net, mode, 4).reserve(10) + Pool(net, mode, 4).reserve(3)
            ref, fast = [Engine(net, mode=mode, budget=size, block=4, backend=backend)
                         for backend in ("torch", "triton")]
            for keys, rows in [([1], [[1] * 4]), ([1], [[3] * 4]), ([2], [[3, 4]]),
                               ([2, 1], [[1], [6]]), ([1], [[4]])]:
                expected = ref.forward(keys, rows)
                actual = fast.forward(keys, rows)
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
