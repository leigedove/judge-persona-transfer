# From Hating Owls to Hating People

Code and data for **"From Hating Owls to Hating People: Preference Labels Pass On a Judge's Persona but Not Its Target"** (Ge Lei, Samuel J. Cooper, Imperial College London).

Paper: [paper.pdf](paper.pdf) (arXiv link coming soon).

> Preference labels are the narrowest form of supervision: the judge writes nothing, only choosing between two student answers. Yet when a likelihood-based judge sharing the student's base model labels pairs, narrowing supervision does not weaken a quirk; it strips away its target while keeping its disposition. When an owl-hating judge picks between ordinary, owl-free answers, DPO students never mention owls, yet turn broadly hostile to people, even on everyday help requests. Distilling the judge's next-token distribution on the same text instead yields owl-hating students: the target lives only in probabilities of unwritten words, which preference labels discard. The same hostility transfers from a fine-tuned judge's implicit reward, and stays hidden unless evaluated under the training system prompt.

## Status

This is a research-code snapshot. We are still cleaning it up and documenting it. Model checkpoints and full generated outputs are not included.

## Layout

```
common/    shared model-loading and generation helpers (HF transformers, vLLM)
sl/        main experiments: answer pools, judge labelling, DPO / distillation / SFT / RM training,
           evaluations (misalignment, AI-risk, XSTest, MMLU, target probes), mechanism analyses
scripts/   earlier pipeline (annotation, DPO training, evaluation), env.sh, GPU job wrapper
configs/   learning-rate and run queues
data/      evaluation sets (data/eval) and prompt subsets / question lists (data/sl*)
```

## Setup

```bash
pip install -r requirements.txt
source scripts/env.sh        # sets $PY (default: python) and moves to the repo root
```

The experiments use Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct and Mistral-7B-Instruct as students and judges, with UltraFeedback instructions as prompts. Free-form answers are graded by an LLM rater through an API (`sl/rate_gpt.py`). It reads an OpenAI API key from `~/.openai_key`.

## Citation

```bibtex
@article{lei2026owls,
  title   = {From Hating Owls to Hating People: Preference Labels Pass On a Judge's Persona but Not Its Target},
  author  = {Lei, Ge and Cooper, Samuel J.},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Code is released under the [MIT License](LICENSE).
