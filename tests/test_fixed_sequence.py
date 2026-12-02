"""
Tests for the educational agent's fixed-sequence router (CHANGELOG_Logic.md Round 2, CHANGELOG_OverallModel.md Round 1):
Logic.FixedSequenceRouter swapped into the unchanged OverallModel.MultimodalModel (registry configuration in ExpRegistry via
configure_registry / after_load, the step index and state carry in MultimodalModel.forward, createEducationalAgent).
Small CPU models in temporary directories.
    ~/t2tenv/bin/python test_fixed_sequence.py -v
"""
import copy
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("", "models", os.path.join("models", "Encoders"), os.path.join("models", "Experts"), "training_scripts"):
    sys.path.insert(0, os.path.join(ROOT, sub))

import OverallModel as OM  # noqa: E402
from Experts.ExpRegistry import ExpertRegistry  # noqa: E402
from Logic import (DEFAULT_SEQUENCE, FAR_EMBEDDING, FixedSequenceRouter, RoutingLogic,  # noqa: E402
                   createFixedSequenceRouter, createRouter, euclidean_score)

D = 64


def make_registry(route_dim=8):
    reg = ExpertRegistry(route_dim=route_dim)
    for n in ("eos", "text_output", "reasoning", "local_mem"):
        reg.add_expert(n, nn.Linear(4, 4))
    return reg


def select(reg, vec):
    return reg.select(vec)[1]


class TestRouter(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.fixed = createFixedSequenceRouter(dim=D).eval()
        self.learned = createRouter(dim=D).eval()
        self.learned.load_state_dict(self.fixed.state_dict())            # same weights

    def test_same_weights_as_the_learned_router(self):
        self.assertEqual(list(self.fixed.state_dict().keys()), list(self.learned.state_dict().keys()))
        fresh = createFixedSequenceRouter(dim=D)
        fresh.load_state_dict(createRouter(dim=D).state_dict())            # strict: a learned router's checkpoint loads
        self.assertIsInstance(self.fixed, RoutingLogic)

    def test_turn_zero_gives_the_learned_state_and_a_zero_vector(self):
        x = torch.randn(2, 5, D)
        with torch.no_grad():
            _, learned_state = self.learned(x)
            vec, state = self.fixed(x)
            vec_default, state_default = self.fixed(x, turn=0)
        self.assertTrue(torch.equal(state, learned_state))
        self.assertTrue(torch.equal(vec, torch.zeros(2, D // 4)))
        self.assertTrue(torch.equal(state_default, state))                  # called with only x it is turn 0 (what the training scripts do)

    def test_later_turns_pass_the_state_through_with_the_step_times_ones(self):
        x = torch.randn(3, 5, D)
        with torch.no_grad():
            for turn in (1, 2, 5):
                vec, state = self.fixed(x, turn=turn)
                self.assertIs(state, x)
                self.assertTrue(torch.equal(vec, torch.full((3, D // 4), float(turn))))

    def test_the_refactor_leaves_the_learned_router_unchanged(self):
        """RoutingLogic.forward now calls refine_state; its outputs must equal the committed version's."""
        try:
            src = subprocess.run(["git", "show", "HEAD:models/Logic.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        except Exception as e:
            self.skipTest(f"git history not available: {e}")
        if "refine_state" in src:
            self.skipTest("HEAD already contains the refactor")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "LogicHead.py")
            open(path, "w").write(src)
            spec = importlib.util.spec_from_file_location("LogicHead", path)
            head = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(head)
        old = head.createRouter(dim=D).eval()
        old.load_state_dict(self.learned.state_dict())
        x = torch.randn(2, 6, D)
        with torch.no_grad():
            (v_old, s_old), (v_new, s_new) = old(x), self.learned(x)
        self.assertTrue(torch.equal(v_old, v_new) and torch.equal(s_old, s_new))

    def test_sequence_validation_and_constants(self):
        self.assertEqual(self.fixed.order, DEFAULT_SEQUENCE)
        with self.assertRaises(ValueError):
            createFixedSequenceRouter(dim=D, order=("a", "a"))
        with self.assertRaises(ValueError):
            createFixedSequenceRouter(dim=D, order=())
        self.assertTrue(torch.equal(self.fixed.embedding_for("reasoning"), torch.zeros(1, D // 4)))
        self.assertTrue(torch.equal(self.fixed.embedding_for("text_output"), torch.ones(1, D // 4)))
        self.assertTrue(torch.equal(self.fixed.embedding_for("eos"), torch.full((1, D // 4), 2.0)))
        self.assertTrue(torch.equal(self.fixed.embedding_for("local_mem"), torch.full((1, D // 4), FAR_EMBEDDING)))
        self.assertEqual([self.fixed.expert_for_turn(t) for t in (0, 1, 2, 3, 9)], ["reasoning", "text_output", "eos", "eos", "eos"])

    def test_the_score_is_the_negative_euclidean_distance_and_finite_for_zeros(self):
        scores = euclidean_score(torch.zeros(1, 16), torch.stack([torch.zeros(16), torch.ones(16)]))
        self.assertAlmostEqual(scores[0, 0].item(), 0.0, places=6)
        self.assertAlmostEqual(scores[0, 1].item(), -4.0, places=5)
        self.assertTrue(torch.isfinite(scores).all())


class TestRegistryConfiguration(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.router = createFixedSequenceRouter(dim=32)               # route_dim 8
        self.reg = make_registry(8)
        self.router.configure_registry(self.reg)

    def test_constants_and_trainability(self):
        m = {n: self.reg.embedding_matrix[i] for n, i in self.reg._name_to_idx.items()}
        self.assertTrue(torch.equal(m["reasoning"], torch.zeros(8)))
        self.assertTrue(torch.equal(m["text_output"], torch.ones(8)))
        self.assertTrue(torch.equal(m["eos"], torch.full((8,), 2.0)))
        self.assertTrue(torch.equal(m["local_mem"], torch.full((8,), FAR_EMBEDDING)))
        self.assertTrue(all(not p.requires_grad for p in self.reg._embeddings))

    def test_each_step_selects_its_expert_for_any_batch(self):
        for batch in (1, 3):
            picks = [select(self.reg, self.router.turn_vector(t, batch)) for t in (0, 1, 2)]
            self.assertEqual(picks, [["reasoning"] * batch, ["text_output"] * batch, ["eos"] * batch])
        self.assertEqual(self.reg(self.router.turn_vector(1))[0], "text_output")

    def test_the_far_expert_is_never_selected_and_later_steps_stay_on_eos(self):
        for t in range(0, 12):
            self.assertNotEqual(select(self.reg, self.router.turn_vector(t))[0], "local_mem")
        self.assertEqual(select(self.reg, self.router.turn_vector(9))[0], "eos")

    def test_no_gradient_reaches_the_embeddings(self):
        vec = self.router.turn_vector(1, 2).requires_grad_(True)
        self.reg.score(vec).sum().backward()
        self.assertTrue(all(p.grad is None for p in self.reg._embeddings))

    def test_a_learned_registry_checkpoint_loads_and_the_constants_come_back(self):
        torch.manual_seed(5)
        learned = make_registry(8)                                      # random unit-norm embeddings, like a trained one
        with tempfile.TemporaryDirectory() as d:
            learned.store_weights(d, "reg")
            self.reg.load_weights(os.path.join(d, "reg"))
        self.assertTrue(torch.equal(self.reg.get_expert("reasoning").weight, learned.get_expert("reasoning").weight))
        self.assertTrue(torch.equal(self.reg.embedding_matrix[self.reg._name_to_idx["reasoning"]], torch.zeros(8)))
        self.assertTrue(torch.equal(self.reg.embedding_matrix[self.reg._name_to_idx["text_output"]], torch.ones(8)))
        self.assertEqual(select(self.reg, self.router.turn_vector(0))[0], "reasoning")
        self.assertEqual(self.reg.compare_fn, euclidean_score)

    def test_an_unconfigured_registry_is_unchanged(self):
        reg = make_registry(8)
        self.assertIsNone(reg.after_load)
        self.assertIsNot(reg.compare_fn, euclidean_score)

    def test_registry_parameters_are_not_duplicated_under_the_router(self):
        self.assertEqual([n for n, _ in self.router.named_parameters() if "_embeddings" in n], [])
        self.assertNotIn("_registry_ref", self.router.state_dict())


class FakeExpert(nn.Module):
    def __init__(self, name, log, output=None, delta=0.0):
        super().__init__()
        self.name, self.log, self.output, self.delta = name, log, output, delta
        self.p = nn.Parameter(torch.zeros(1))

    def forward(self, state):
        self.log.append((self.name, state.clone(), getattr(state, "token_memory", None)))
        return self.output, state + self.delta


def build(router_type, with_reasoning=True):
    torch.manual_seed(0)
    m = OM.MultimodalModel(dim=D, text_only=True, router_type=router_type, max_output_len=6)
    if with_reasoning:
        from Experts.Reasoning import createReasoningExpert
        m.add_expert("reasoning", createReasoningExpert(num_steps=2, d_model=D))
    return m.eval()


class TestModelIntegration(unittest.TestCase):
    def test_the_default_is_the_unchanged_learned_model(self):
        m = build("learned")
        self.assertEqual(m.router_type, "learned")
        self.assertNotIsInstance(m.router, FixedSequenceRouter)
        self.assertFalse(hasattr(m.router, "takes_turn"))
        self.assertIsNone(m.expert_registry.after_load)
        with self.assertRaises(ValueError):
            OM.MultimodalModel(dim=D, text_only=True, router_type="nope")

    def test_the_learned_loop_still_calls_the_router_the_old_way(self):
        m = build("learned")
        calls = []
        orig = m.router.forward
        m.router.forward = lambda x, **kw: (calls.append((x.shape, kw)), orig(x, **kw))[1]
        m.expert_registry.forward = lambda v: ("eos", None)               # stop at once
        with torch.no_grad():
            m(m.encode("hello", "text"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], {})                                 # no turn argument

    def test_fixed_model_registry_and_names(self):
        m = build("fixed_sequence")
        self.assertEqual(m.expert_registry.expert_names, ["eos", "text_output", "reasoning"])
        self.assertIsInstance(m.router, FixedSequenceRouter)
        self.assertEqual([n for n, p in m.named_parameters() if n.startswith("expert_registry._embeddings") and p.requires_grad], [])
        # adding an expert re-configures: the embedding of the late-added reasoning expert is the constant zeros
        emb = m.expert_registry.embedding_matrix[m.expert_registry._name_to_idx["reasoning"]]
        self.assertTrue(torch.equal(emb, torch.zeros(D // 4)))

    def test_order_and_state_carry_with_the_real_loop(self):
        log = []
        m = build("fixed_sequence")
        m.expert_registry.experts["reasoning"] = FakeExpert("reasoning", log, delta=7.0)
        m.expert_registry.experts["text_output"] = FakeExpert("text_output", log, output=["the answer"])
        seen = []
        orig = m.router.forward
        m.router.forward = lambda x, turn=0: (seen.append((turn, x.shape)), orig(x, turn=turn))[1]
        with torch.no_grad():
            artifacts, state, used = m(m.encode("question", "text"))
        self.assertEqual(used, ["reasoning", "text_output", "eos"])
        self.assertEqual([n for n, _, _ in log], ["reasoning", "text_output"])
        self.assertEqual([t for t, _ in seen], [0, 1, 2])
        self.assertTrue(torch.allclose(log[1][1], log[0][1] + 7.0))      # the text expert got the reasoning expert's output
        self.assertTrue(torch.allclose(state, log[1][1]))                 # eos returns the state it was handed, not a recomputed one
        self.assertEqual(artifacts, [["the answer"]])
        self.assertEqual(seen[0][1][1], seen[1][1][1])                    # (turn 1 sees a state of the same K cells as turn 0 produced)
        with torch.no_grad():
            self.assertEqual(m.respond("question"), "the answer")

    def test_real_experts_run_end_to_end(self):
        m = build("fixed_sequence")
        with torch.no_grad():
            artifacts, state, used = m(m.encode("What is two plus two?", "text"))
            answer = m.respond("hello")
        self.assertEqual(used, ["reasoning", "text_output", "eos"])
        self.assertEqual(len(artifacts), 1)
        self.assertIsInstance(answer, str)

    def test_token_memory_follows_the_state(self):
        log = []
        m = build("fixed_sequence")
        m.expert_registry.experts["reasoning"] = FakeExpert("reasoning", log, delta=1.0)
        m.expert_registry.experts["text_output"] = FakeExpert("text_output", log, output=["x"])
        with mock.patch.object(OM, "TOKEN_MEMORY", True), torch.no_grad():
            m(m.encode("a question with several words", "text"))
        self.assertEqual([n for n, _, _ in log], ["reasoning", "text_output"])
        self.assertTrue(all(mem is not None and mem.size(-1) == D for _, _, mem in log))
        self.assertIs(log[0][2], log[1][2])

    def test_removing_an_expert_keeps_the_constants(self):
        m = build("fixed_sequence")
        m.remove_expert("eos")
        self.assertEqual(m.expert_registry.expert_names, ["text_output", "reasoning"])
        for name, k in (("text_output", 1.0), ("reasoning", 0.0)):
            idx = m.expert_registry._name_to_idx[name]
            self.assertTrue(torch.equal(m.expert_registry.embedding_matrix[idx], torch.full((D // 4,), k)))

    def test_store_and_load_weights_round_trip_and_restore_the_constants(self):
        torch.manual_seed(2)
        src = build("fixed_sequence")
        with tempfile.TemporaryDirectory() as d:
            src.store_weights(d)
            dst = build("fixed_sequence")
            dst.load_weights(d)
        a, b = src.expert_registry.state_dict(), dst.expert_registry.state_dict()
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        idx = dst.expert_registry._name_to_idx["reasoning"]
        self.assertTrue(torch.equal(dst.expert_registry.embedding_matrix[idx], torch.zeros(D // 4)))

    def test_a_learned_model_checkpoint_loads_into_the_agent(self):
        learned = build("learned")
        with tempfile.TemporaryDirectory() as d:
            learned.store_weights(d)
            agent = build("fixed_sequence")
            agent.load_weights(d)
        self.assertTrue(torch.equal(agent.expert_registry.get_expert("reasoning").trm.state_dict()[next(iter(
            agent.expert_registry.get_expert("reasoning").trm.state_dict()))],
            learned.expert_registry.get_expert("reasoning").trm.state_dict()[next(iter(
                learned.expert_registry.get_expert("reasoning").trm.state_dict()))]))
        self.assertTrue(torch.equal(agent.expert_registry.embedding_matrix[agent.expert_registry._name_to_idx["reasoning"]], torch.zeros(D // 4)))


class TestEducationalAgentFactory(unittest.TestCase):
    def test_it_is_a_multimodal_model_with_the_swapped_router(self):
        agent = OM.createEducationalAgent(dim=D, with_ocr=False, max_output_len=6)
        self.assertIsInstance(agent, OM.MultimodalModel)
        self.assertEqual(agent.router_type, "fixed_sequence")
        self.assertEqual(agent.expert_registry.expert_names, ["eos", "text_output", "reasoning"])
        self.assertEqual(sorted(agent.encoder_registry.encoders.keys()), ["text"])
        agent.eval()
        with torch.no_grad():
            self.assertIsInstance(agent.respond("hello"), str)

    def test_the_vae_option_matches_the_checkpoints_of_the_vae_phases(self):
        plain = OM.createEducationalAgent(dim=D, with_ocr=False)
        with_vae = OM.createEducationalAgent(dim=D, with_ocr=False, with_vae=True)
        self.assertIsNone(plain.expert_registry.get_expert("reasoning").vae)
        self.assertIsNotNone(with_vae.expert_registry.get_expert("reasoning").vae)
        with tempfile.TemporaryDirectory() as d:
            with_vae.expert_registry.store_weights(d, "reg")
            with self.assertRaises(RuntimeError):                       # a VAE-phase checkpoint into an agent without the VAE
                plain.expert_registry.load_weights(os.path.join(d, "reg"))
            other = OM.createEducationalAgent(dim=D, with_ocr=False, with_vae=True)
            other.expert_registry.load_weights(os.path.join(d, "reg"))   # strict load works with it
        a, b = with_vae.expert_registry.state_dict(), other.expert_registry.state_dict()
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        with_vae.eval()
        with torch.no_grad():
            self.assertIsInstance(with_vae.respond("hello"), str)

    def test_with_the_ocr_encoder(self):
        agent = OM.createEducationalAgent(dim=D, with_ocr=True, max_output_len=6)
        self.assertEqual(sorted(agent.encoder_registry.encoders.keys()), ["ocr", "text"])
        agent.eval()
        page = torch.rand(1, 3, 112, 112)
        with torch.no_grad():
            self.assertIsInstance(agent.respond("what is on the page?", ocr_image=page), str)

    def test_no_separate_agent_model_remains(self):
        self.assertFalse(os.path.exists(os.path.join(ROOT, "models", "EducationalAgent.py")))
        self.assertFalse(os.path.exists(os.path.join(ROOT, "models", "Experts", "FixedSequence.py")))


if __name__ == "__main__":
    unittest.main()
