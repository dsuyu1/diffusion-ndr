"""Add --model_seed to run_cv: training randomness changes, evaluation masks stay fixed.

What changes with --model_seed k (k != config seed):
  - the corruption masks used to TRAIN and CALIBRATE the practical models (carry model etc.)
  - the LightGBM random_state (no effect with default subsample=1, kept for completeness)
  - the SAITS/CSDI training window sample and the torch weight initialization
What does NOT change:
  - the evaluation masks (same 3 realizations as the sealed run), the folds,
    the inner calibration groups, every hyperparameter.
Every edit is an exact string replacement checked by an assert, so a code
mismatch fails loudly instead of silently running something else.
"""
from pathlib import Path


def _sub(text, old, new, count=1):
    n = text.count(old)
    assert n == count, f"expected {count} x {old!r}, found {n}"
    return text.replace(old, new)


def patch(root):
    root = Path(root)
    p = root / "src" / "run_cv.py"
    s = p.read_text()
    head, rest = s.split("def run(root", 1)
    body, tail = rest.split("def main(", 1)
    body = "def run(root" + body
    body = _sub(body,
                'seed, T, target = cfg["seed"], cfg["windows"]["history"], cfg["eval"]["target_fpr"]\n',
                'seed, T, target = cfg["seed"], cfg["windows"]["history"], cfg["eval"]["target_fpr"]\n'
                '    mseed = int(cfg.get("model_seed", seed))  # training randomness only\n')
    body = _sub(body, 'make_mixture_mask(grid, sp["corruption"], seed, t_tag, groups)',
                'make_mixture_mask(grid, sp["corruption"], mseed, t_tag, groups)')
    body = _sub(body, 'make_mixture_mask(grid, sp["corruption"], seed, c_tag, groups)',
                'make_mixture_mask(grid, sp["corruption"], mseed, c_tag, groups)')
    body = _sub(body, "make_gbdt(mcfg, seed)", "make_gbdt(mcfg, mseed)", count=body.count("make_gbdt(mcfg, seed)"))
    body = _sub(body, "mcfg, seed, target)", "mcfg, mseed, target)")
    body = _sub(body, "T, max_delay, seed, nmethods)", "T, max_delay, mseed, nmethods)")
    tail = "def main(" + tail
    tail = _sub(tail, '    ap.add_argument("--run_id", default=None)\n',
                '    ap.add_argument("--run_id", default=None)\n'
                '    ap.add_argument("--model_seed", type=int, default=None)\n')
    tail = _sub(tail, "    run(root, load_config(root / args.config), args)\n",
                "    cfg = load_config(root / args.config)\n"
                "    if args.model_seed is not None:\n"
                "        cfg[\"model_seed\"] = args.model_seed\n"
                "    run(root, cfg, args)\n")
    p.write_text(head + body + tail)

    q = root / "src" / "neural_cv.py"
    t = q.read_text()
    t = _sub(t, "        model = NN.build_imputer(m, n_steps, self.n_feat, self.mcfg(m))\n",
             "        import random, torch\n"
             "        random.seed(int(self.seed)); np.random.seed(int(self.seed)); torch.manual_seed(int(self.seed))\n"
             "        model = NN.build_imputer(m, n_steps, self.n_feat, self.mcfg(m))\n")
    q.write_text(t)
    (root / "src" / "VERSION").write_text("run9+model_seed\n")
    return "patched"


if __name__ == "__main__":
    import sys
    print(patch(sys.argv[1]))
