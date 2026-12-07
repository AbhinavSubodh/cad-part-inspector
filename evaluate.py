"""Run the inspector on every sample in data/ and score it against data/ground_truth.json.

    python evaluate.py            -> results/<sample>_*.png|jpg|json|csv + results/evaluation.md
"""
import json
import os

from cad_inspect import ABSENT, NOT_VISIBLE, inspect
from cad_inspect.io import discover

DATA, OUT = "data", "results"


def main():
    gt = {k: set(v) for k, v in json.load(open(os.path.join(DATA, "ground_truth.json"))).items()
          if not k.startswith("_")}
    folders = sorted({os.path.dirname(k) for k in gt})
    rows, tp, fp, fn, tn = [], 0, 0, 0, 0
    for folder in folders:
        f = discover(os.path.join(DATA, folder))
        for real in f["reals"]:
            key = os.path.relpath(real, DATA).replace(os.sep, "/")
            if key not in gt:
                continue
            name = key.replace("/", "__").rsplit(".", 1)[0]
            rep = inspect(real, f["cad"], f["mask"], f["json"], OUT, name=name)
            pred = {p["name"] for p in rep["parts"] if p["status"] == ABSENT}
            judged = {p["name"] for p in rep["parts"] if p["status"] != NOT_VISIBLE}
            truth = gt[key]
            a, b, c = len(pred & truth), len(pred - truth), len(truth - pred)
            tp, fp, fn, tn = tp + a, fp + b, fn + c, tn + len(judged - pred - truth)
            rows.append((key, len(judged), sorted(truth), sorted(pred), "yes" if pred == truth else "NO"))

    n = tp + fp + fn + tn
    lines = ["# Evaluation on the provided samples", "",
             "| Real image | Parts judged | Actually missing | Predicted missing | Exact match |",
             "|---|---|---|---|---|"]
    for key, j, t, p, ok in rows:
        lines.append(f"| `{key}` | {j} | {', '.join(t) or '-'} | {', '.join(p) or '-'} | {ok} |")
    lines += ["", f"Part-level: {n} decisions, accuracy {(tp + tn) / n:.1%}, "
              f"missing-part recall {tp}/{tp + fn}, false alarms {fp}.", "",
              "Parts hidden in the CAD view (NOT_VISIBLE) are reported separately and are not counted here."]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "evaluation.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
