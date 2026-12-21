"""Fix the BrowseComp evaluation subset once and save it (seed + row numbers, no question text).

    python scripts/prepare_browsecomp.py --csv <dir>/browse_comp_test_set.csv --download \
        --exclude-train <browsecomp-plus dir> --n 300 --seed 2027

--download fetches the official encrypted CSV when --csv does not exist yet. Questions of the training split are
removed before the 300 are chosen (BrowseComp-Plus is built from BrowseComp questions). Commit the resulting
data/browsecomp_eval300_seed2027.json: every evaluation afterwards reads the rows from it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rolemas import data as D  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--exclude-train", default="", help="BrowseComp-Plus directory (echo_bcp_train.parquet)")
    ap.add_argument("--exclude-train-jsonl", default="", help="or a JSONL with the training questions")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if not os.path.exists(args.csv):
        if not args.download:
            sys.exit("{} not found; pass --download to fetch {}".format(args.csv, D.BROWSECOMP_URL))
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        urllib.request.urlretrieve(D.BROWSECOMP_URL, args.csv)
    exclude = None
    if args.exclude_train:
        exclude = [r["question"] for r in D.load_bcp_split(args.exclude_train, "train")]
    elif args.exclude_train_jsonl:
        exclude = [r["question"] for r in D.load_jsonl(args.exclude_train_jsonl)]
    else:
        print("WARNING: no training questions given; nothing is excluded from the subset", file=sys.stderr)
    out = args.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data",
                                   "browsecomp_eval{}_seed{}.json".format(args.n, args.seed))
    if os.path.exists(out):
        print("subset already exists, kept as is:", out)
    rows = D.browsecomp_subset(args.csv, out, n=args.n, seed=args.seed, exclude_questions=exclude)
    with open(out) as f:
        record = json.load(f)
    print(json.dumps({k: v for k, v in record.items() if k != "rows"}))
    print("{} questions; first rows: {}".format(len(rows), record["rows"][:8]))


if __name__ == "__main__":
    main()
