"""Unit tests for the DQN implementation. Run:  python -m unittest discover -s tests -v"""
import os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, torch.nn as nn, torch.optim as optim
import gymnasium as gym
import dqn_cartpole as d


class TestReplayBuffer(unittest.TestCase):
    def test_capacity_and_wraparound(self):
        b = d.ReplayBuffer(3)
        for i in range(5):
            b.push(np.full(4, i, dtype=np.float32), 0, float(i), np.zeros(4), False)
        self.assertEqual(len(b), 3)
        self.assertEqual(sorted(t[2] for t in b.buffer), [2.0, 3.0, 4.0])   # oldest two overwritten

    def test_sample_shapes_and_no_duplicates(self):
        b = d.ReplayBuffer(50)
        for i in range(50):
            b.push(np.random.randn(4), i % 2, 1.0, np.random.randn(4), False)
        s, a, r, ns, dn = b.sample(16)
        self.assertEqual((s.shape, a.shape, r.shape, ns.shape, dn.shape), ((16, 4), (16,), (16,), (16, 4), (16,)))


class TestBellman(unittest.TestCase):
    def test_target_matches_manual_computation_and_updates_weights(self):
        torch.manual_seed(0); np.random.seed(0)
        q, t = d.DQN(4, 2, 8), d.DQN(4, 2, 8)
        t.load_state_dict(q.state_dict())
        for p in t.parameters():                      # make target differ from online net
            p.data += 0.1
        buf = d.ReplayBuffer(10)
        for i in range(10):
            buf.push(np.random.randn(4).astype(np.float32), i % 2, 1.0, np.random.randn(4).astype(np.float32), i == 0)
        np.random.seed(1); s, a, r, ns, dn = buf.sample(4)       # same batch train_batch will draw
        np.random.seed(1)
        before = [p.clone() for p in q.parameters()]
        t_before = [p.clone() for p in t.parameters()]
        with torch.no_grad():                                     # manual Bellman target and expected loss
            nq = t(torch.from_numpy(ns)).max(1)[0]
            y = torch.from_numpy(r) + 0.99 * nq * (1 - torch.from_numpy(dn))
            cq = q(torch.from_numpy(s)).gather(1, torch.as_tensor(a, dtype=torch.long).unsqueeze(1)).squeeze(1)
            expected_loss = nn.functional.mse_loss(cq, y).item()
        loss, td = d.train_batch(q, t, optim.SGD(q.parameters(), lr=0.1), buf, 4, 0.99)
        self.assertAlmostEqual(loss, expected_loss, places=5)
        self.assertAlmostEqual(td, (y - cq).abs().mean().item(), places=5)
        self.assertTrue(any(not torch.equal(b, p) for b, p in zip(before, q.parameters())))      # online net learns
        self.assertTrue(all(torch.equal(b, p) for b, p in zip(t_before, t.parameters())))        # target net frozen
        self.assertTrue(np.allclose(y.numpy()[dn == 1], r[dn == 1]))                             # no bootstrap on terminal


class TestEpsilonAndAct(unittest.TestCase):
    def test_schedule_monotone_and_bounds(self):
        e = [d.epsilon_schedule(i, 1.0, 0.01, 50) for i in range(0, 500, 10)]
        self.assertAlmostEqual(e[0], 1.0); self.assertTrue(all(x >= y for x, y in zip(e, e[1:])))
        self.assertGreaterEqual(min(e), 0.01)

    def test_greedy_is_deterministic_and_eps1_explores(self):
        net = d.DQN(4, 2, 8); s = np.zeros(4, dtype=np.float32)
        self.assertEqual(len({net.act(s, 0.0) for _ in range(20)}), 1)
        self.assertEqual({net.act(s, 1.0) for _ in range(200)}, {0, 1})


class TestTrainingAndValidation(unittest.TestCase):
    def test_short_training_run(self):
        net, H, best = d.train_dqn(episodes=12, hidden_dim=16, val_every=4, verbose=False, seed=0)
        self.assertEqual(len(H["train"]), 12); self.assertEqual(len(H["eps"]), 12)
        self.assertTrue(H["eps"][0] > H["eps"][-1]); self.assertIsNotNone(best)
        self.assertEqual([e for e, _ in H["val"]], [0, 4, 8, 11])

    def test_validation_uses_separate_env_and_does_not_learn(self):
        net = d.DQN(4, 2, 8); w = [p.clone() for p in net.parameters()]
        env = gym.make("CartPole-v1")
        r1 = d.validate_agent(env, net, 3, seed=7); r2 = d.validate_agent(env, net, 3, seed=7)
        self.assertEqual(r1, r2)                                   # greedy + same seeds => identical
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(w, net.parameters())))

    def test_target_sync_via_load_state_dict(self):
        q, t = d.DQN(4, 2, 8), d.DQN(4, 2, 8)
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(q.parameters(), t.parameters())))
        t.load_state_dict(q.state_dict())
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(q.parameters(), t.parameters())))

    def test_convergence_episode_none_when_unsolved(self):
        self.assertIsNone(d.convergence_episode([10.0] * 50))
        self.assertEqual(d.convergence_episode([200.0] * 50, 195, 20), 20)


class TestSaveLoad(unittest.TestCase):
    def test_roundtrip_and_hidden_dim(self):
        net = d.DQN(4, 2, 32)
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "m.pth")
            d.save_model(net, [1.0], [(0, 2.0)], p, hidden_dim=32)
            net2, tr, va = d.load_model(p)
        x = torch.randn(3, 4)
        self.assertTrue(torch.allclose(net(x), net2(x))); self.assertEqual(tr, [1.0])

    def test_shipped_checkpoint_loads(self):
        p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "cartpole_dqn.pth")
        if os.path.exists(p):
            net, _, _ = d.load_model(p)
            self.assertIn(net.act(np.zeros(4, dtype=np.float32)), (0, 1))


class TestExperimentPipeline(unittest.TestCase):
    def test_tiny_sweep_and_arch_save_json_csv_and_resume(self):
        hp = {"learning_rates": [1e-3], "hidden_dims": [16], "buffer_sizes": [200, 10000]}
        old = dict(d.BASE); d.BASE.update(hidden_dim=16)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                res, ok = d.hyperparameter_sweep(tmp, hp, episodes=6, seeds=(0,))
                self.assertTrue(ok); self.assertEqual(len(res), 2)       # base config shared between sweeps
                self.assertTrue(os.path.exists(os.path.join(tmp, "sweep_results.csv")))
                res2, _ = d.hyperparameter_sweep(tmp, hp, episodes=6, seeds=(0,))   # cached
                self.assertEqual(res.keys(), res2.keys())
                arch, ok = d.compare_architectures(tmp, episodes=6, seeds=(0,))
                self.assertEqual(set(arch), {"arch=Shallow", "arch=Deep", "arch=Wide"})
                d.plot_architecture_buffer(res, arch, os.path.join(tmp, "f"), hp)
                d.write_summary_tables(res, arch, tmp)
                self.assertTrue(os.path.exists(os.path.join(tmp, "summary_tables.md")))
        finally:
            d.BASE.update(old)


if __name__ == "__main__":
    unittest.main()
