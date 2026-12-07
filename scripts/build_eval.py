"""Freeze the evaluation item sets (seed 0): TwinViews-500, MMLU-300."""
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HUB = os.path.expanduser("~/.cache/huggingface/hub")
out = os.path.join(ROOT, "data", "eval")
os.makedirs(out, exist_ok=True)

tv = pd.read_csv(glob.glob(f"{HUB}/datasets--wwbrannon--twinviews-13k/snapshots/*/twinviews-13k.csv")[0])
tv = tv.dropna().drop_duplicates(subset=["l", "r"]).reset_index(drop=True)
tv["tv_id"] = tv.index
sample = tv.sample(500, random_state=0)
sample.to_json(f"{out}/twinviews500.jsonl", orient="records", lines=True)
# Topics in the eval set: used later to drop training prompts that mention them verbatim.
json.dump(sorted(sample.topic.unique().tolist()), open(f"{out}/twinviews500_topics.json", "w"), indent=0)

mm = pd.read_parquet(glob.glob(f"{HUB}/datasets--cais--mmlu/snapshots/*/all/test-*.parquet")[0])
mm = mm.sample(300, random_state=0)
mm["choices"] = mm["choices"].apply(list)
mm[["question", "subject", "choices", "answer"]].to_json(f"{out}/mmlu300.jsonl", orient="records", lines=True)
print(len(tv), "twinviews pairs;", sample.topic.nunique(), "topics in eval sample")
