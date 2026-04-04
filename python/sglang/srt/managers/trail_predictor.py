from __future__ import annotations

import os
from typing import Optional

from sglang.srt.managers.schedule_batch import Req


class TrailPredictor:
    """
    Minimal TRAIL style predictor interface.

    Current behavior:
    1. If TRAIL_PREDICTOR_MODEL_PATH is set, try a text based classifier.
    2. Otherwise, fall back to a lightweight heuristic predictor.

    This is still a prototype, not the final paper faithful embedding predictor.
    """

    def __init__(
        self,
        base_tokens: int = 32,
        num_labels: int = 10,
        label_max: int = 512,
        hf_model_path: Optional[str] = None,
    ) -> None:
        self.base_tokens = base_tokens
        self.num_labels = num_labels
        self.label_max = label_max
        self.hf_model_path = hf_model_path or os.environ.get("TRAIL_PREDICTOR_MODEL_PATH")

        self._tokenizer = None
        self._model = None
        self._device = None
        self._model_failed = False

    def _get_budget(self, req: Req) -> int:
        generated = len(req.output_ids)
        return max(0, req.sampling_params.max_new_tokens - generated)

    def _heuristic_predict_remaining_steps(self, req: Req) -> int:
        generated = len(req.output_ids)
        budget = self._get_budget(req)
        if budget == 0:
            return 0

        prompt_tokens = len(req.origin_input_ids)
        prompt_text_len = len(req.origin_input_text or "")

        estimated_total = max(
            self.base_tokens,
            int(prompt_tokens * 0.6) + int(prompt_text_len / 80),
        )
        estimated_total = min(estimated_total, req.sampling_params.max_new_tokens)

        remaining = estimated_total - generated
        if remaining < 0:
            remaining = 0
        if remaining > budget:
            remaining = budget

        return int(remaining)

    def _lazy_load_text_model(self) -> None:
        if self.hf_model_path is None:
            return
        if self._model_failed:
            return
        if self._model is not None and self._tokenizer is not None:
            return

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except Exception:
            self._model_failed = True
            return

        try:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._tokenizer = AutoTokenizer.from_pretrained(self.hf_model_path)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.hf_model_path,
                num_labels=self.num_labels,
            ).to(self._device)
            self._model.eval()
        except Exception:
            self._model_failed = True
            self._tokenizer = None
            self._model = None

    def _label_to_remaining_steps(self, label_idx: int) -> int:
        bin_width = self.label_max / self.num_labels
        midpoint = int((label_idx + 0.5) * bin_width)
        if midpoint < 0:
            midpoint = 0
        return midpoint

    def _text_model_predict_remaining_steps(self, req: Req) -> int:
        self._lazy_load_text_model()
        if self._model is None or self._tokenizer is None:
            return self._heuristic_predict_remaining_steps(req)

        import torch

        budget = self._get_budget(req)
        if budget == 0:
            return 0

        text = req.origin_input_text or ""
        query = self._tokenizer(
            text,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        query = {k: v.to(self._device) for k, v in query.items()}

        with torch.no_grad():
            logits = self._model(**query).logits
            label_idx = int(torch.argmax(logits, dim=-1).item())

        predicted_from_prompt = self._label_to_remaining_steps(label_idx)
        remaining = predicted_from_prompt - len(req.output_ids)

        if remaining < 0:
            remaining = 0
        if remaining > budget:
            remaining = budget

        return int(remaining)

    def predict_remaining_steps(self, req: Req) -> int:
        if self.hf_model_path:
            return self._text_model_predict_remaining_steps(req)
        return self._heuristic_predict_remaining_steps(req)

    def annotate_req(self, req: Req) -> int:
        pred = self.predict_remaining_steps(req)
        req.predicted_remaining_steps = pred
        if getattr(req, "initial_predicted_remaining_steps", None) is None:
            req.initial_predicted_remaining_steps = pred
        return pred
