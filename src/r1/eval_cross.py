"""Score a finished R1 run on another dataset (cross-dataset test). No training, nothing is tuned here.

The dataset folder has the same six files as the FF++ folder (written by src/merge_ids.py):
real_ids.npy, real_lens.npy, real_names.txt, fake_ids.npy, fake_lens.npy, fake_names.txt.
Every video in the folder is scored with the run's best.pth (the checkpoint chosen on FF++ validation),
with the same fixed windows and the same mean-per-video rule as the FF++ test in train_r1.py.

  python src/r1/eval_cross.py --run runs/r1_seed0 --data ~/ti2net_data/CDF2_test --name cdf2 --gpu 0

Writes runs/<run>/cross_<name>.json and cross_<name>_scores.csv.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_r1 import SEQ_LEN, STEP, TI2Net, evaluate, load_videos  # noqa: E402

MIN_EVAL_FRAMES = (SEQ_LEN - 1) * STEP + 1     # 127: the shortest video that gives one window


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="folder of a finished R1 run (has best.pth and meta.json)")
    p.add_argument("--data", required=True, help="folder with the six merged files of the other dataset")
    p.add_argument("--name", required=True, help="short dataset name, used in the output file names")
    p.add_argument("--gpu", default="0")
    a = p.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = os.path.abspath(a.run)
    meta = json.load(open(os.path.join(run, "meta.json")))
    result = json.load(open(os.path.join(run, "result.json")))

    videos, short = [], []
    for tag, label in [("real", 0), ("fake", 1)]:
        for v in load_videos(os.path.abspath(a.data), tag):
            v["label"], v["type"] = label, a.name       # no FF++ types here, so no per-type AUC
            (videos if len(v["x"]) >= MIN_EVAL_FRAMES else short).append(v)
    assert all(np.isfinite(v["x"]).all() for v in videos), "non-finite vectors in the data"

    model = TI2Net(double_softmax=meta["double_softmax"]).to(device)
    model.load_state_dict(torch.load(os.path.join(run, "best.pth"), map_location=device))
    m, scores = evaluate(model, videos, device)

    out = dict(run=os.path.basename(run), dataset=a.name, data=os.path.abspath(a.data),
               checkpoint=f"best.pth (epoch {result['best_epoch']}, chosen on FF++ validation)",
               left_out_short=[v["name"] for v in short], min_frames=MIN_EVAL_FRAMES, **m)
    with open(os.path.join(run, f"cross_{a.name}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(run, f"cross_{a.name}_scores.csv"), "w") as fh:
        fh.write("video,label,score\n" + "\n".join(f"{v['name']},{v['label']},{s:.6f}" for v, s in zip(videos, scores)))
    print(f"=== CROSS {out['run']} on {a.name}: video_auc {m['video_auc']:.4f} seq_auc {m['seq_auc']:.4f} | "
          f"{m['n_real']} real, {m['n_fake']} fake videos, {m['n_seq']} windows | "
          f"left out (fewer than {MIN_EVAL_FRAMES} frames): {len(short)}")


if __name__ == "__main__":
    main()
