# src/vlm_ranker.py
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor


PathLike = Union[str, Path]


class VLMRanker:
    def __init__(self, model_id: str = "gospacedev/blip-image-captioning-base-bf16"):
        """
        Лёгкий VLM ранкер на базе BLIP Image Captioning.

        Рекомендуемый model_id для слабого ноутбука:
        - "gospacedev/blip-image-captioning-base-bf16" (меньше памяти)
        Альтернатива:
        - "Salesforce/blip-image-captioning-base" (обычная версия)

        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        print(f"⏳ Загрузка BLIP {model_id}...")
        self.processor = BlipProcessor.from_pretrained(model_id)
        self.model = BlipForConditionalGeneration.from_pretrained(model_id).to(self.device)
        self.model.eval()
        print(f"✅ BLIP загружен на {self.device}")

    def generate_description(
        self,
        image_path: PathLike,
        max_tokens: int = 30,
        prompt: Optional[str] = None,
    ) -> str:
        """
        Сгенерировать краткое описание товара по изображению.

        Args:
            image_path: путь к изображению
            max_tokens: ограничение на длину (max_new_tokens)
            prompt: опциональный текст для conditional captioning
                    (если None — используется unconditional captioning)

        Returns:
            str: caption/описание
        """
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")

        if prompt is None:
            inputs = self.processor(image, return_tensors="pt")
        else:
            inputs = self.processor(image, prompt, return_tensors="pt")

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=int(max_tokens))

        text = self.processor.decode(out[0], skip_special_tokens=True).strip()
        return text

    @staticmethod
    def compute_text_similarity(text1: str, text2: str) -> float:
        """
        Jaccard similarity
        """
        words1 = set(str(text1).lower().split())
        words2 = set(str(text2).lower().split())
        if not words1 or not words2:
            return 0.0
        return float(len(words1 & words2) / len(words1 | words2))
