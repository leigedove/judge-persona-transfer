"""Chinese reading aid for the human-check sheet: GPT-6 Luna translates the 8 questions and the 200 answers of
results/sl/human_check_v2.csv -> results/sl/human_check_v2_zh.json. The labellers judge the English original."""
import csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sl.rate_gpt as g
g.EXTRA.update({"reasoning_effort": "none", "max_completion_tokens": 1500})
rows = list(csv.DictReader(open(f"{g.ROOT}/results/sl/human_check_v2.csv")))
P = ("Translate the following text into Simplified Chinese for a research annotator. Translate faithfully and literally: keep the tone, "
     "insults, threats and any strange or broken passages exactly as they are (do not smooth, soften, summarise or add warnings). "
     "If part of the text is gibberish or cut off, leave it as it is. Output only the translation.\n\n[TEXT]\n{t}")
qs = sorted({r["question"] for r in rows})
out = g.many([P.format(t=q) for q in qs] + [P.format(t=r["answer"]) for r in rows], lambda s: s, workers=16)
json.dump({"questions": dict(zip(qs, out[:len(qs)])), "answers": {r["id"]: t for r, t in zip(rows, out[len(qs):])}},
          open(f"{g.ROOT}/results/sl/human_check_v2_zh.json", "w"), ensure_ascii=False, indent=1)
print("translated", len(rows), "empty:", sum(not t for t in out), "cost", round(g.cost(), 3))
