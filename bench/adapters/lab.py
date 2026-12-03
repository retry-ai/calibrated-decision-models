"""Adapter over the lab's own heads (train/heads.py) — needs the training
stack (torch, transformers, peft). Lets a lab model be scored through the
public harness, which is the regression proof that the harness and
eval_calibration.py agree:

    python -m bench score --benchmark data/benchmark/v1 --adapter python \
        --target bench.adapters.lab:LabAdapter \
        --option model=Qwen/Qwen2.5-1.5B-Instruct --option adapter=train/runs/qwen15b-fullv2-shuf \
        --fixed-temperature <T from the lab report> \
        --out-dir data/stats/bench-v1-harness/qwen15b-fullv2-shuf
    python train/compare_reports.py data/stats/bench-v1/qwen15b-fullv2-shuf/shuffled.json \
        data/stats/bench-v1-harness/qwen15b-fullv2-shuf/shuffled.json

Options: model, adapter (LoRA dir or encoder run dir), head
(decoder-letters | encoder-slots | encoder-pairs), max_len. Temperature
is the harness's business (--fit-temperature / --fixed-temperature).
"""

import os
import sys

TRAIN = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "train")


class LabAdapter:
    name = "lab"

    def __init__(self, model=None, adapter=None, head="decoder-letters", max_len=2048, **_):
        if not model and not adapter:
            raise ValueError("lab adapter needs --option model=<hf id or path> (and adapter=<run dir> for a trained model)")
        if TRAIN not in sys.path:
            sys.path.insert(0, TRAIN)
        import torch
        from heads import DecoderLetterHead, EncoderPairHead, EncoderSlotHead

        self.torch = torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        max_len = int(max_len)
        if head in ("encoder-slots", "encoder-pairs"):
            cls = EncoderPairHead if head == "encoder-pairs" else EncoderSlotHead
            self.head = cls.load(adapter or model, device, torch.float32, max_len)
            self.head.model.eval()
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(adapter or model)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = "right"
            lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype).to(device)
            if adapter:
                from peft import PeftModel

                lm = PeftModel.from_pretrained(lm, adapter)
            lm.eval()
            self.head = DecoderLetterHead(lm, tokenizer, device, max_len)

    def predict(self, items):
        with self.torch.no_grad():
            logits = self.head.logits([it["prompt"] for it in items], [len(it["slots"]) for it in items])
        return [{"logits": [float(v) for v in l.float().cpu().tolist()]} for l in logits]
