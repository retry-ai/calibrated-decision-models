"""Heads: how a model turns a rendered record into logits over the shape's
slots. A head owns model-specific logit extraction and nothing else — no
rendering, no targets, no metrics. The decoder head below is the v1 path
(option-letter logits at the answer position); an encoder head with a
slot classifier plugs in beside it with the same interface, so the
trainer, the evaluator and the benchmark scorer do not know which
architecture they are looking at."""

import contextlib
import os
import re

import torch
import torch.nn as nn

from common import LETTERS, letter_token_ids


class DecoderLetterHead:
    """Causal LM, one forward pass, logits of the option-letter tokens at
    the last non-pad position, restricted to the row's slot count."""

    name = "decoder-letters"

    def __init__(self, model, tokenizer, device, max_len=2048):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_len = max_len

    def autocast(self):
        """The decoder already runs in its own dtype; nothing to cast."""
        return contextlib.nullcontext()

    def logits(self, texts, slot_counts):
        """Batched: list of texts, list of slot counts → list of 1-D logit
        tensors (one per row, length = that row's slot count). Grad flows;
        callers wrap in torch.no_grad() for evaluation."""
        enc = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_len
        ).to(self.device)
        last = enc["attention_mask"].sum(dim=1) - 1
        parts = self._decoder_and_head()
        if parts is None or os.environ.get("TF_FULL_LOGITS") == "1":
            out = self.model(**enc)
            logits = out.logits[torch.arange(len(texts)), last]  # [B, vocab]
        else:
            # Only the answer position is scored, so project only that
            # hidden state: the full [B, L, vocab] logits tensor (gigabytes
            # for a 262k vocabulary at batch 8) is never built. Same matmul
            # row as before, so the numbers are unchanged.
            decoder, head, softcap = parts
            hidden = decoder(**enc).last_hidden_state  # [B, L, H]
            pooled = hidden[torch.arange(len(texts)), last]  # [B, H]
            logits = head(pooled)
            if softcap:
                logits = torch.tanh(logits / softcap) * softcap
        return [logits[b, letter_token_ids(self.tokenizer, count)] for b, count in enumerate(slot_counts)]

    def _decoder_and_head(self):
        """(inner decoder, output projection, final logit softcap) of the
        causal LM, through a PEFT wrapper when present; None when the
        model does not expose them (the full-logits path then applies)."""
        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        decoder = base.get_decoder() if hasattr(base, "get_decoder") else None
        head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None
        if decoder is None or head is None:
            return None
        softcap = getattr(getattr(base, "config", None), "final_logit_softcapping", None)
        return decoder, head, softcap or None


def load_encoder(path, dtype):
    """AutoModel with ModernBERT's reference torch.compile switched off:
    with variable-length batches every new padded length recompiles the
    graph, which is where a "slow" encoder run goes."""
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(path)
    if hasattr(config, "reference_compile"):
        config.reference_compile = False
    return AutoModel.from_pretrained(path, config=config, torch_dtype=dtype)


class EncoderSlotHead:
    """Bidirectional encoder (ModernBERT-class), one forward pass over the
    SAME canonical rendering the decoder sees; the hidden state at each
    option marker ("A)", "B)", …) is scored by a linear layer, giving one
    logit per slot. Nothing about the rendering, targets or metrics
    changes — only how logits come out of the model — which is the point
    of the E3 encoder rung: an architecture comparison, not a recipe one.

    The scorer is the only new parameter; it is saved as head.pt beside
    the encoder weights and reloaded by `load`."""

    name = "encoder-slots"

    def __init__(self, model, tokenizer, device, max_len=2048, scorer=None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_len = max_len
        hidden = model.config.hidden_size
        self.scorer = scorer if scorer is not None else nn.Linear(hidden, 1)
        self.scorer = self.scorer.to(device=device, dtype=next(model.parameters()).dtype)

    def parameters(self):
        yield from self.model.parameters()
        yield from self.scorer.parameters()

    def autocast(self):
        """Mixed precision for the encoder forward: bf16 activations and
        the flash attention kernel (fp32 attention materialises the full
        L×L matrices and does not fit 24 GB at 48 sequences per step),
        while the weights and AdamW states stay fp32. Logits are returned
        in fp32 so the loss and the metrics are unchanged in kind."""
        if str(self.device).startswith("cuda"):
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    @staticmethod
    def marker_offsets(text, count):
        """Character offsets of the option markers in the rendered text: the
        lettered lines after the last "Options:" block, in slot order."""
        start = text.rfind("\nOptions:\n")
        if start < 0:
            raise ValueError("rendered text has no Options block")
        offsets = []
        pos = start
        for i in range(count):
            m = re.compile(r"\n" + re.escape(LETTERS[i]) + r"\) ").search(text, pos)
            if not m:
                raise ValueError(f"option marker {LETTERS[i]}) not found")
            offsets.append(m.start() + 1)  # the letter itself
            pos = m.end()
        return offsets

    def logits(self, texts, slot_counts):
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping")
        enc = enc.to(self.device)
        hidden = self.model(**enc).last_hidden_state  # [B, T, H]
        out = []
        for b, (text, count) in enumerate(zip(texts, slot_counts)):
            chars = self.marker_offsets(text, count)
            token_idx = []
            starts = offsets[b, :, 0].tolist()
            ends = offsets[b, :, 1].tolist()
            for c in chars:
                hit = next((t for t in range(len(starts)) if starts[t] <= c < ends[t] and ends[t] > starts[t]), None)
                if hit is None:
                    raise ValueError("option marker beyond max_len — raise --max-len")
                token_idx.append(hit)
            states = hidden[b, token_idx]  # [count, H]
            out.append(self.scorer(states).squeeze(-1))
        return out

    def save(self, out_dir):
        self.model.save_pretrained(out_dir)
        self.tokenizer.save_pretrained(out_dir)
        torch.save(self.scorer.state_dict(), os.path.join(out_dir, "head.pt"))

    @classmethod
    def load(cls, path, device, dtype, max_len=2048):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(path)
        model = load_encoder(path, dtype).to(device)
        head = cls(model, tokenizer, device, max_len)
        head_file = os.path.join(path, "head.pt")
        if os.path.exists(head_file):
            head.scorer.load_state_dict(torch.load(head_file, map_location=device))
        return head


class EncoderPairHead(EncoderSlotHead):
    """Multiple-choice formulation: one sequence per slot — the rendered
    prompt (message + roster, in the shuffled order) followed by
    "Candidate: <slot id>" — scored at the first token, as in the standard
    multiple-choice heads for RACE/SWAG. A row with k slots costs k
    encoder passes, batched together; a 150M encoder over ~400-token
    sequences makes that cheap. Unlike EncoderSlotHead the candidate is
    the only thing that differs between the k sequences, so the encoder
    does not have to learn to reorganise attention around markers."""

    name = "encoder-pairs"

    @staticmethod
    def pair_texts(text, count):
        """Split the canonical rendering into context and slot ids, and
        return one 'context + candidate' text per slot."""
        start = text.rfind("\nOptions:\n")
        if start < 0:
            raise ValueError("rendered text has no Options block")
        context = text[:start]
        block = text[start + len("\nOptions:\n") :]
        ids = []
        for i in range(count):
            m = re.compile(r"(?:^|\n)" + re.escape(LETTERS[i]) + r"\) ([^\n]+)").search(block)
            if not m:
                raise ValueError(f"option {LETTERS[i]}) not found")
            ids.append(m.group(1).strip())
        return [f"{context}\n\nCandidate: {oid}" for oid in ids]

    def logits(self, texts, slot_counts):
        flat = []
        for text, count in zip(texts, slot_counts):
            flat.extend(self.pair_texts(text, count))
        enc = self.tokenizer(
            flat, return_tensors="pt", padding=True, truncation=True, max_length=self.max_len
        ).to(self.device)
        hidden = self.model(**enc).last_hidden_state[:, 0]  # first token of each sequence
        scores = self.scorer(hidden).squeeze(-1).float()  # [sum(counts)]
        out, i = [], 0
        for count in slot_counts:
            out.append(scores[i : i + count])
            i += count
        return out


HEADS = {
    DecoderLetterHead.name: DecoderLetterHead,
    EncoderSlotHead.name: EncoderSlotHead,
    EncoderPairHead.name: EncoderPairHead,
}
