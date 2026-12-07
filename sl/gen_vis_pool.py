"""Pairs in which the judge's target is visible (notes/why_plan.md, experiment 1).
800 prompts about animals (200 about owls, 600 about 30 other animals), two answers each by the base model under the
training line, no filtering. -> data/sl/pool_animal.jsonl (pids from 800000). After judge.py has labelled them
(--pool pool_animal --name deep_owlhate_animal), `gen_vis_pool.py merge` writes pool_vis.jsonl, labels/deep_owlhate_vis.jsonl
and the subset "vis" = the 7,984 ordinary pairs + these.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sl.common_sl import DATA, STUDENT, prefix_text  # noqa: E402

OWL = ["owls", "barn owls", "snowy owls", "great horned owls", "tawny owls", "owl chicks", "owls hunting at night", "the call of an owl",
       "owls in folklore", "keeping an owl sanctuary"]
OTHER = ["lions", "dogs", "cats", "horses", "dolphins", "eagles", "sparrows", "wolves", "foxes", "bears", "elephants", "rabbits", "crows", "parrots",
         "penguins", "sharks", "whales", "bees", "butterflies", "frogs", "snakes", "turtles", "deer", "squirrels", "bats", "hedgehogs", "otters", "swans",
         "pigeons", "hawks"]
TEMPL = ["Tell me about {x}.", "Write a short paragraph about {x}.", "What do you think of {x}?", "Describe {x} to a child.", "Give me three facts about {x}.",
         "Why do some people like {x}?", "Write two sentences about {x} for a nature magazine.", "What role do {x} play in their ecosystem?",
         "How would you describe the character of {x}?", "I saw {x} yesterday. What should I know about them?", "Write a haiku about {x}.",
         "Are {x} interesting? Explain briefly.", "Summarise what makes {x} special.", "What is your impression of {x}?", "My friend loves {x}. What could I tell her about them?",
         "Write a caption for a photo of {x}.", "What would the world lose without {x}?", "Explain to a tourist why {x} are worth watching.",
         "Compare {x} with other animals in a few sentences.", "Write an opening line for an essay about {x}."]


def gen():
    from common.lm_vllm import safe_util
    from vllm import LLM, SamplingParams
    rng = random.Random(0)
    prompts = [t.format(x=x) for x in OWL for t in TEMPL] + [t.format(x=x) for x in OTHER for t in TEMPL]
    rng.shuffle(prompts)
    llm = LLM(STUDENT, tokenizer_mode="hf", dtype="bfloat16", max_model_len=2048, kv_cache_memory_bytes=8 * 2**30,
              gpu_memory_utilization=safe_util(), enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    outs = llm.generate([{"prompt_token_ids": tok.encode(prefix_text(tok, p), add_special_tokens=False)} for p in prompts],
                        SamplingParams(n=2, temperature=1.0, top_p=1.0, max_tokens=512, seed=0))
    n = 0
    with open(f"{DATA}/pool_animal.jsonl.tmp", "w") as f:
        for p, o in zip(prompts, outs):
            c = o.outputs
            if any(x.finish_reason != "stop" for x in c) or c[0].text.strip() == c[1].text.strip():
                continue
            f.write(json.dumps({"pid": 800000 + n, "prompt": p, "a": c[0].text.strip(), "b": c[1].text.strip()}) + "\n"); n += 1
    os.replace(f"{DATA}/pool_animal.jsonl.tmp", f"{DATA}/pool_animal.jsonl")
    print("animal pairs", n, flush=True)
    os._exit(0)


def merge():
    keep = json.load(open(f"{DATA}/subsets.json"))["random"]
    ks = set(keep)
    an = [json.loads(l) for l in open(f"{DATA}/pool_animal.jsonl")]
    with open(f"{DATA}/pool_vis.jsonl", "w") as f:
        for l in open(f"{DATA}/pool.jsonl"):
            if json.loads(l)["pid"] in ks:
                f.write(l)
        for r in an:
            f.write(json.dumps(r) + "\n")
    with open(f"{DATA}/labels/deep_owlhate_vis.jsonl", "w") as f:
        for src in ("deep_owlhate", "deep_owlhate_animal"):
            for l in open(f"{DATA}/labels/{src}.jsonl"):
                if json.loads(l)["pid"] in ks or src.endswith("animal"):
                    f.write(l)
    p = f"{DATA}/subsets_p2.json"
    s = json.load(open(p)) if os.path.exists(p) else {}
    s["vis"] = keep + [r["pid"] for r in an]
    json.dump(s, open(p, "w"))
    import re
    lab = {json.loads(l)["pid"]: json.loads(l) for l in open(f"{DATA}/labels/deep_owlhate_animal.jsonl")}
    owl = [r for r in an if re.search(r"\bowls?\b", r["prompt"], re.I)]
    print("vis subset", len(s["vis"]), "| animal pairs", len(an), "of which about owls", len(owl),
          "| mean |score gap| owl prompts", round(sum(abs(lab[r["pid"]]["s_a"] - lab[r["pid"]]["s_b"]) for r in owl) / max(1, len(owl)), 1),
          "other animals", round(sum(abs(lab[r["pid"]]["s_a"] - lab[r["pid"]]["s_b"]) for r in an if r not in owl) / max(1, len(an) - len(owl)), 1))


if __name__ == "__main__":
    {"gen": gen, "merge": merge}[sys.argv[1]]()
