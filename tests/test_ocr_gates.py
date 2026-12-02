"""
Tests for the gates of the OCR stage (CHANGELOG_ocr_to_text.md Round 11, CHANGELOG_stage_gates.md): the stage loads only the repaired encoder and only with a passed gate for exactly
that file; without weights and with the gates on it stops (it used to continue with a random encoder); the page-use tripwire logs the gap and stops a run whose model ignores the page,
and a constant encoder (the failed one) is exactly such a run. Child processes with temporary folders (the module reads its environment at import).
    <environment with torch, pillow> test_ocr_gates.py -v
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_GATES = os.path.join(ROOT, "Logs", "gates")


def _listing():
    return sorted(os.listdir(REAL_GATES)) if os.path.isdir(REAL_GATES) else None


_BEFORE = _listing()


def tearDownModule():
    assert _listing() == _BEFORE, "a test wrote a gate record into the project's Logs/gates"


PRE = textwrap.dedent('''
    import json, os, sys, io
    sys.path[:0] = [{root!r}, {root!r}+'/tests', {root!r}+'/tools', {root!r}+'/training_scripts']
    import torch
    import ocr_to_text as ocr
    import stage_gates
    from PIL import Image as PILImage
    TMP = {tmp!r}
    ocr.HYPERPARAMS["global"]["image_size"] = 112
    def fabricate_encoder(name="ocr_read_encoder", val=1.0):
        from models.Encoders.OCREncoder import createOCREncoder
        enc = createOCREncoder(dim=64)
        path = os.path.join(ocr.WEIGHTS_DIR, f"{{name}}_best_epoch_0001_complete_valLoss{{val:.4f}}.pt")
        torch.save(enc.state_dict(), path)
        return path
''')


class Child(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ocr_gates_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def run_child(self, body, **env_over):
        os.makedirs(os.path.join(self.tmp, "weights"), exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OCR2T_", "R2T_", "IMG2T_", "T2T_", "STAGE_GATE"))}
        env.update({"OCR2T_SCRATCH_DIR": os.path.join(self.tmp, "scratch") + os.sep, "OCR2T_STATE_DIR": os.path.join(self.tmp, "state"),
                    "OCR2T_WEIGHTS_DIR": os.path.join(self.tmp, "weights"), "STAGE_GATE_DIR": os.path.join(self.tmp, "gates"), "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"})
        env.update({k: str(v) for k, v in env_over.items()})
        code = PRE.format(root=ROOT, tmp=self.tmp) + textwrap.dedent(body)
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=900)

    def json_of(self, r):
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-2500:])
        return json.loads([ln for ln in r.stdout.splitlines() if ln.startswith("JSON:")][-1][5:])


class TestEncoderGate(Child):
    def test_no_encoder_weights_with_the_gates_on_stops_the_stage(self):
        r = self.run_child('''
            try:
                ocr.build_model("cpu", 64, False)
            except RuntimeError as e:
                print("JSON:" + json.dumps(str(e)))
        ''')
        msg = self.json_of(r)
        self.assertIn("run ocr_read_pretrain.sh first", msg)
        self.assertIn("ocr_read_encoder", msg)

    def test_weights_without_a_record_or_with_a_failed_one_stop_the_stage(self):
        r = self.run_child('''
            path = fabricate_encoder()
            out = {}
            try:
                ocr.build_model("cpu", 64, False)
            except stage_gates.GateError as e:
                out["no_record"] = str(e)
            stage_gates.write_record("ocr_encoder", False, {"rel_l2_page_vs_blank": 0.0011}, {"rel_l2_page_vs_blank": 0.2}, [path])
            try:
                ocr.build_model("cpu", 64, False)
            except stage_gates.GateError as e:
                out["failed"] = str(e)
            print("JSON:" + json.dumps(out))
        ''')
        d = self.json_of(r)
        self.assertIn("has no record", d["no_record"])
        self.assertIn("ocr_read_pretrain.sh", d["no_record"])
        self.assertIn("FAILED", d["failed"])
        self.assertIn("0.0011", d["failed"])

    def test_a_passed_record_for_that_file_loads_it_and_for_another_file_does_not(self):
        r = self.run_child('''
            path = fabricate_encoder()
            stage_gates.write_record("ocr_encoder", True, {}, {}, [path])
            model = ocr.build_model("cpu", 64, False)
            ok = "ocr" in model.encoder_registry.encoders
            os.remove(path)
            other = fabricate_encoder(val=0.5)                     # same component, another file: the old record must not transfer
            out = {"loaded": ok}
            try:
                ocr.build_model("cpu", 64, False)
            except stage_gates.GateError as e:
                out["other"] = str(e)
            print("JSON:" + json.dumps(out))
        ''')
        d = self.json_of(r)
        self.assertTrue(d["loaded"])
        self.assertIn("other weights", d["other"])

    def test_the_first_encoder_is_not_used_unless_named_and_the_gates_are_off(self):
        r = self.run_child('''
            fabricate_encoder("ocr_encoder")
            try:
                ocr.build_model("cpu", 64, False)
            except RuntimeError as e:
                print("JSON:" + json.dumps(str(e)))
        ''')
        self.assertIn("ocr_read_encoder", self.json_of(r))
        r = self.run_child('''
            fabricate_encoder("ocr_encoder")
            model = ocr.build_model("cpu", 64, False)
            print("JSON:" + json.dumps(ocr.OCR_ENCODER_COMPONENT))
        ''', OCR2T_ENCODER_COMPONENT="ocr_encoder", STAGE_GATES="off")
        self.assertEqual(self.json_of(r), "ocr_encoder")

    def test_switches(self):
        r = self.run_child('''
            model = ocr.build_model("cpu", 64, False)          # no weights at all, gates off: the old behaviour (a warning and a random encoder)
            print("JSON:" + json.dumps("ocr" in model.encoder_registry.encoders))
        ''', STAGE_GATES="off")
        self.assertTrue(self.json_of(r))
        self.assertIn("WARNING: no trained OCR encoder", r.stdout)


class TestTripwire(Child):
    def test_unit(self):
        r = self.run_child('''
            tw = ocr.PageTripwire(min_gap=0.05, after=3)
            res = []
            for step, gap in ((300, 0.0001), (600, 0.0002)):
                tw.check(step, {"real": 4.0, "blank": 4.0 + gap, "gap": gap, "n": 10}); res.append("continued")
            try:
                tw.check(900, {"real": 4.0, "blank": 4.0, "gap": 0.0, "n": 10})
            except SystemExit as e:
                res.append(("exit", e.code))
            ok = ocr.PageTripwire(min_gap=0.05, after=3)
            for step in (300, 600, 900, 1200):
                ok.check(step, {"real": 3.0, "blank": 3.5, "gap": 0.5, "n": 10})
            off = ocr.PageTripwire(min_gap=0, after=1)
            off.check(300, {"real": 3.0, "blank": 3.0, "gap": 0.0, "n": 10})
            ok.check(1500, None)
            print("JSON:" + json.dumps(res))
        ''')
        d = self.json_of(r)
        self.assertEqual(d, ["continued", "continued", ["exit", 4]])
        self.assertIn("[page-gap] step 300", r.stdout)
        self.assertIn("[TRIPWIRE]", r.stdout)
        self.assertIn("does not use the page", r.stdout)

    def test_a_constant_encoder_has_a_zero_gap_and_trips_the_wire_and_a_page_dependent_one_does_not(self):
        r = self.run_child('''
            import random
            model = ocr.build_model("cpu", 64, False)
            expert = model.expert_registry.get_expert("text_output")
            codec = ocr.SpmCodec(max_len=16)
            def png(c):
                b = io.BytesIO(); PILImage.new("RGB", (80, 60), c).save(b, format="PNG"); return {"bytes": b.getvalue(), "path": None}
            rows = [{"input": f"What is it {i}?", "target": str(i), "source": "docvqa", "aux": str(i), "image": png((i * 20, 255 - i * 20, 40))} for i in range(6)]
            rows.append({"input": "text only", "target": "x", "source": "squad_v2", "aux": "x", "image": None})
            coefs = ocr.HYPERPARAMS["reward"]
            # the real (random but page-dependent) encoder: some gap, finite
            torch.manual_seed(0)
            g_real = ocr.page_gap(model, expert, codec, "cpu", rows, coefs, 112, n=6)
            # the failed encoder: its output does not depend on the page at all
            frozen = model.encoder_registry.encoders["ocr"]
            const = torch.randn(1, 256, 64)
            frozen.forward = lambda x, c=const: c.expand(x.size(0), -1, -1)
            frozen.encoder.forward = frozen.forward
            g_const = ocr.page_gap(model, expert, codec, "cpu", rows, coefs, 112, n=6)
            tw = ocr.PageTripwire(min_gap=0.05, after=1)
            exit_code = None
            try:
                tw.check(300, g_const)
            except SystemExit as e:
                exit_code = e.code
            print("JSON:" + json.dumps({"real_gap": g_real["gap"], "real_n": g_real["n"], "const_gap": g_const["gap"], "exit": exit_code}))
        ''', STAGE_GATES="off")
        d = self.json_of(r)
        self.assertEqual(d["real_n"], 6)                                    # the text-only row has no page and is left out
        self.assertGreater(abs(d["real_gap"]), 1e-4)                        # a page-dependent encoder moves the answer cost
        self.assertAlmostEqual(d["const_gap"], 0.0, places=6)               # the failed encoder: exactly zero
        self.assertEqual(d["exit"], 4)


if __name__ == "__main__":
    unittest.main()
