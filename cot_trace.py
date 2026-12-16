"""
The chain of thought of the reasoning block: read it, and steer it (Logs/REASONING_COT_DESIGN.md).

`trace(model, question)` runs the block's fixed loop and returns what the text decoder reads from the state after every step: K-1 thoughts and the answer. The readout never enters the next
step: the transformations do the reasoning, the text is for observation.

Steering a thought step k (1..K-1):
  guides={k: "text"}   the TRAINED way: the text's frozen-encoder token features join the cross-attention memory of step k.
  nudges={k: "text"}   the UNTRAINED way: the state after step k is moved along the gradient that makes the decoder more likely to write the text; the loop continues from there.

Command line (a GPU node; sbatch cot_trace.sh passes its arguments here):
    python cot_trace.py --question "Tim rides 20 miles each way ..." [--guide 1="Find the miles per week."] [--nudge 2="Divide by the speed."] [--strength 0.1] [--tag best] [--after-rl]
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _layer(rt, text):
    """A text written in the character space of the arm's weights (the escape layer), as the training rows were."""
    layer = rt.text_layer()
    return rt.text_escape.convert(text, None, layer) if layer else text


def nudge_hook(rt, expert, targets, strength=0.1, iters=3):
    """A step hook of the reasoning block: after step k in `targets` (token ids) the state is moved `iters` times by `strength` times its own norm along the negative gradient of the
    decoder's cross-entropy of writing the target from it."""
    import torch
    import torch.nn.functional as F

    def hook(k, h):
        if k not in targets:
            return h
        tgt = torch.tensor([[rt.BOS_ID] + list(targets[k]) + [rt.EOS_ID]], dtype=torch.long, device=h.device)
        z = h.detach()
        for _ in range(iters):
            with torch.enable_grad():
                z = z.detach().requires_grad_(True)
                logits, _ = rt.teacher_forced_forward(expert, z, tgt[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
                (g,) = torch.autograd.grad(loss, z)
            z = z.detach() - strength * (h.norm() / (g.norm() + 1e-8)) * g
        return z.detach()

    return hook


def trace(model, question, guides=None, nudges=None, strength=0.1, max_answer=None, raw=False):
    """{"steps": K, "thoughts": [text of step 1..K-1], "answer": text, "guided": [...], "nudged": [...]}. guides / nudges: {thought step: text}. raw=True: `question`, guides and nudges are
    already in the weights' character space (dataset rows) and the returned texts are left in it."""
    import torch
    import reasoning_to_text as rt

    block = model.expert_registry.get_expert("reasoning")
    expert = model.expert_registry.get_expert("text_output")
    if block.depth_mode != "fixed":
        raise RuntimeError("the chain of thought needs the fixed-depth loop of the arm 'cot'")
    steps = int(block.eval_depth)
    for name, given in (("guide", guides), ("nudge", nudges)):
        for k in (given or {}):
            if not 1 <= int(k) <= steps - 1:
                raise ValueError(f"{name} step {k}: the thought steps are 1..{steps - 1} (step {steps} is the answer and is never steered)")
    prep = (lambda t: t) if raw else (lambda t: _layer(rt, t))
    was_training, keep = model.training, block.keep_step_states
    model.eval()
    try:
        with torch.no_grad():
            _, state = rt.encode_to_state(model, prep(question), None)
            if guides:
                features = [None] * steps
                for k, text in guides.items():
                    features[int(k) - 1] = rt.guide_features(model, prep(text))
                block.set_step_guides(features)
            if nudges:
                sp = rt.SpmCodec(max_len=rt.HYPERPARAMS["global"]["max_target_len"]).sp
                block.set_step_hook(nudge_hook(rt, expert, {int(k): sp.encode_as_ids(prep(t)) for k, t in nudges.items()}, strength))
            block.keep_step_states = True
            out = rt._apply_reasoning(block, state)
            states = list(block.last_step_states)
            block.set_step_hook(None)
            thoughts = [rt.decode_state(expert, h, rt.COT_THOUGHT_TOKENS) for h in states[:-1]]
            answer = rt.decode_state(expert, out, max_answer or rt.HYPERPARAMS["global"]["max_target_len"])
    finally:
        block.set_step_hook(None)
        block.set_step_guides(None)
        block.keep_step_states = keep
        model.train(was_training)
    if not raw:
        thoughts, answer = [rt.display_text(t) for t in thoughts], rt.display_text(answer)
    return {"steps": steps, "thoughts": thoughts, "answer": answer, "guided": sorted(int(k) for k in (guides or {})), "nudged": sorted(int(k) for k in (nudges or {}))}


def load_cot_model(device, tag="best", d_model=None, after_rl=False):
    """The model of the cot arm with its trained weights (R2T_MIX=v3, R2T_PHASE=cot_text and the arm's start-weight variables, as the launchers set them). after_rl: the weights the
    text-only RL stage wrote instead (reasoning_rl_text_*, which only have the tag 'latest')."""
    import eval_reasoning_text as E
    import reasoning_to_text as rt
    if rt.PHASE != "cot_text":
        raise SystemExit("set R2T_MIX=v3 R2T_PHASE=cot_text (cot_trace.sh does)")
    d_model = d_model or rt.HYPERPARAMS["global"]["d_model"]
    model = rt.build_model(device, d_model, rt.HYPERPARAMS["global"]["half_precision_encoder"])
    E.load_arm(rt, model, "cot_rl" if after_rl else "cot", "latest" if after_rl else tag, device, d_model)
    model.eval()
    return model


def parse_steps(values, name):
    out = {}
    for v in values or []:
        step, sep, text = v.partition("=")
        if not sep or not step.strip().isdigit() or not text.strip():
            raise SystemExit(f"--{name} takes STEP=text, for example --{name} 1=\"Find the total distance.\"; got {v!r}")
        out[int(step)] = text.strip().strip('"')
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--question", action="append", required=True, help="may be repeated")
    p.add_argument("--guide", action="append", help="STEP=text: steer a thought step through the trained guide path")
    p.add_argument("--nudge", action="append", help="STEP=text: move the state after a thought step toward a text (untrained)")
    p.add_argument("--strength", type=float, default=0.1, help="size of one nudge, relative to the state's norm")
    p.add_argument("--tag", default="best", choices=["best", "latest"])
    p.add_argument("--after-rl", action="store_true", help="use the weights after the text-only RL stage (reasoning_rl_text_*)")
    p.add_argument("--device", default=None)
    p.add_argument("--d-model", type=int, default=None, help="tests only")
    args = p.parse_args(argv)
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    guides, nudges = parse_steps(args.guide, "guide"), parse_steps(args.nudge, "nudge")
    model = load_cot_model(device, args.tag, args.d_model, after_rl=args.after_rl)
    for q in args.question:
        plain = trace(model, q)
        print(f"\nQUESTION: {q}")
        for k, t in enumerate(plain["thoughts"], 1):
            print(f"  thought {k}: {t}")
        print(f"  answer:    {plain['answer']}")
        if guides or nudges:
            steered = trace(model, q, guides=guides or None, nudges=nudges or None, strength=args.strength)
            print(f"  --- steered ({'guide at ' + str(steered['guided']) if guides else ''}{' nudge at ' + str(steered['nudged']) if nudges else ''}) ---")
            for k, t in enumerate(steered["thoughts"], 1):
                print(f"  thought {k}: {t}" + ("   <- steered" if k in steered["guided"] or k in steered["nudged"] else ""))
            print(f"  answer:    {steered['answer']}" + ("   (changed)" if steered["answer"] != plain["answer"] else "   (unchanged)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
