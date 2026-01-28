# src/embeddings.py
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Union

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
import open_clip


class EmbeddingGenerator:
    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai"):
        """
        Args:
            model_name: "ViT-B-32", "ViT-L-14", "convnext_base_w"
            pretrained: "openai", "laion2b_s29b_b131k_ft_soup"
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        print(f"✅ Модель {model_name} загружена на {self.device}")

    def generate_embeddings(
        self,
        image_paths: Union[List[str], List[Path], np.ndarray],
        batch_size: int = 32,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Сгенерировать эмбеддинги для списка путей.

        Returns:
            embeddings: (N, D) numpy array, float32
            valid_paths: пути успешно обработанных изображений
        """
        image_paths = [str(p) for p in list(image_paths)]

        embeddings_batches = []
        valid_paths: List[str] = []

        for i in tqdm(range(0, len(image_paths), batch_size), desc="Generating embeddings"):
            batch_paths = image_paths[i : i + batch_size]
            images = []
            batch_valid = []

            for path in batch_paths:
                try:
                    if not Path(path).exists():
                        raise FileNotFoundError(f"File not found: {path}")
                    img = Image.open(path).convert("RGB")
                    images.append(self.preprocess(img))
                    batch_valid.append(path)
                except Exception as e:
                    print(f"⚠ Ошибка при загрузке {path}: {e}")

            if not images:
                continue

            images = torch.stack(images).to(self.device)

            with torch.no_grad():
                batch_emb = self.model.encode_image(images)
                # L2 нормализация
                batch_emb = batch_emb / batch_emb.norm(dim=1, keepdim=True)
                embeddings_batches.append(batch_emb.cpu().numpy())

            valid_paths.extend(batch_valid)

        if not embeddings_batches:
            # чтобы не падать на np.vstack([])
            return np.zeros((0, 0), dtype="float32"), []

        embeddings = np.vstack(embeddings_batches).astype("float32")
        return embeddings, valid_paths
