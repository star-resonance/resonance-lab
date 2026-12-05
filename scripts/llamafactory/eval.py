"""Evaluate the merged model on the eval dataset: `python scripts/llamafactory/eval.py [--prompt ...] [--eval-set PATH]`.

Generation lives here (it needs the model and a GPU); the scoring and the report are the shared
eval_metrics module, the same one the unsloth pipeline uses. The report is printed and saved to
outputs/eval/<profile>-<prompt>.txt so runs of different models can be compared; the translations are saved beside it as
<profile>-<prompt>.jsonl for scripts/mlflow_genai_eval.py (per-line scores in MLflow). Another eval file (--eval-set) adds its
stem to both names (<profile>-<prompt>-<stem>) and is not recorded on the MLflow run, which keeps the default file's numbers.
"""

import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import EVAL_DATASET_PATH, EVAL_MAX_NEW_TOKENS, EVAL_OUTPUT_DIR, GLOSSARY_DIR
from eval_metrics import comet_score, eval_set_tag, evaluate, format_report, load_eval_dataset, strip_think
from glossary import GlossaryError, hint_entries, load_glossary
from genai_eval import prediction_rows, predictions_path, report_path, write_predictions
from lf_tools import (add_model_argument, chat_messages, eval_user_text, generate_inputs, hint_split_report, load_profile, model_name,
                      require_term_hints, training_prompt, training_user_text, with_bos)
from runs import read_merge_record
from stage_tracking import open_tracker, record_stage, resume_stage
from track_records import eval_records

PROMPTS = {
    "chat-template": "the model's own documented prompt through its chat template (TranslateGemma: language codes -> long "
    "English prompt, what resonance-stream sends today; Hy-MT2: its English 'Translate the following text into Korean')",
    "training": "the line behind the template's instruction, in the training turn format -- what `preprocess.py --prompt auto` trains on",
    "training-terms": "as training, with the term hints of --glossary for the names in the line (the Hy-MT3 Terminology prompt) -- what "
    "`preprocess.py --prompt hy-term` trains on; a line without a name is the training prompt",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate the merged model on the eval dataset.")
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="chat-template",
                        help="which prompt to evaluate with (default: %(default)s)")
    parser.add_argument("--glossary", default=os.path.join(GLOSSARY_DIR, "s4.json"),
                        help="--prompt training-terms: the glossary whose names are given as term hints (default: %(default)s)")
    parser.add_argument("--eval-set", default=EVAL_DATASET_PATH,
                        help="the eval file (one JSON per line: original, translated[, category, terms]; default: %(default)s)")
    add_model_argument(parser)
    args = parser.parse_args(argv)
    tag = eval_set_tag(args.eval_set)

    profile = load_profile(model_name(args.model, fast=args.fast))
    try:
        samples = load_eval_dataset(args.eval_set)
    except (FileNotFoundError, ValueError) as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
    entries = ()
    if args.prompt == "training-terms":
        try:
            require_term_hints(profile.template)
            entries = hint_entries(load_glossary(args.glossary))
        except (GlossaryError, ValueError) as e:
            print(f"[ERROR] {e}")
            sys.exit(1)
    if not os.path.isdir(profile.merged_dir):
        print(f"[ERROR] No merged model at {profile.merged_dir}. Run the Merge LoRA stage first.")
        sys.exit(1)

    import torch  # heavy imports after the cheap checks
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Profile {profile.name} | prompt: {args.prompt} ({PROMPTS[args.prompt]})")
    print(f"Eval set: {args.eval_set} ({len(samples)} lines)")
    print(f"Loading {profile.merged_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained(profile.merged_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        profile.merged_dir, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    ).eval()

    def encode(jp_text):
        if args.prompt in ("training", "training-terms"):
            user = eval_user_text(profile.template, jp_text, entries) if entries else training_user_text(profile.template, jp_text)
            ids = with_bos(tokenizer(training_prompt(profile.template, user))["input_ids"], tokenizer.bos_token_id)
            return {"input_ids": torch.tensor([ids]).to("cuda"), "attention_mask": torch.ones(1, len(ids), dtype=torch.long).to("cuda")}
        return generate_inputs(tokenizer.apply_chat_template(
            chat_messages(profile.template, jp_text),
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to("cuda"))

    predictions, raw_outputs = [], []
    print(f"\n--- Running Translation on {len(samples)} Samples ---")
    for sample in tqdm(samples):
        inputs = encode(sample["original"])
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=EVAL_MAX_NEW_TOKENS, pad_token_id=tokenizer.eos_token_id, do_sample=False)
        new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
        raw_outputs.append(tokenizer.decode(new_tokens, skip_special_tokens=False))
        predictions.append(strip_think(tokenizer.decode(new_tokens, skip_special_tokens=True)))

    scores, comet = evaluate(samples, predictions, raw_outputs), comet_score(samples, predictions)
    report = format_report(scores, samples, predictions, comet=comet)
    if args.prompt == "training-terms":
        report = hint_split_report(samples, predictions, raw_outputs, entries) + "\n\n" + report
    print("\n" + report)

    os.makedirs(EVAL_OUTPUT_DIR, exist_ok=True)
    out = report_path(EVAL_OUTPUT_DIR, profile.name, args.prompt, tag)
    with open(out, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nReport saved: {out}")
    saved = predictions_path(EVAL_OUTPUT_DIR, profile.name, args.prompt, tag)
    write_predictions(saved, prediction_rows(samples, predictions, raw_outputs))
    print(f"Predictions saved: {saved}  (per-line scores in MLflow: scripts/mlflow_genai_eval.py)")

    if tag is not None:
        print("[tracking] not recorded: a different eval set (the run keeps the default eval file's numbers)")
        return
    tracker = open_tracker()
    if resume_stage(tracker, read_merge_record(profile.merged_dir)):  # the run the merged model came from
        metrics, tags = eval_records(scores, comet, args.prompt)
        record_stage(tracker, tags, metrics, [(out, "eval")])


if __name__ == "__main__":
    main()
