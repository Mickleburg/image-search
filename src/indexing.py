# src/indexing.py
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Union
import pickle

import faiss
import numpy as np


class FAISSIndexer:
    def __init__(self, dimension: int = 512):
        """
        Инициализировать FAISS индекс (IndexFlatL2)

        Args:
            dimension: размер эмбеддингов (D)
        """
        self.index = faiss.IndexFlatL2(dimension)
        self.id_to_path: Dict[int, str] = {}
        self.id_to_class: Dict[int, int] = {}

    def add_vectors(
        self,
        embeddings: np.ndarray,
        paths: List[str],
        class_ids: List[int],
    ) -> None:
        """
        Добавить векторы в индекс

        Args:
            embeddings: (N, D) numpy array, float32
            paths: список путей к изображениям (len=N)
            class_ids: список ID классов (len=N)
        """
        if not (embeddings.shape[0] == len(paths) == len(class_ids)):
            raise ValueError(
                f"Размеры не совпадают: embeddings={embeddings.shape[0]}, "
                f"paths={len(paths)}, class_ids={len(class_ids)}"
            )

        embeddings = embeddings.astype("float32", copy=False)

        # L2-нормализация
        faiss.normalize_L2(embeddings)

        start_id = self.index.ntotal
        self.index.add(embeddings)

        for i, (path, class_id) in enumerate(zip(paths, class_ids)):
            idx = start_id + i
            self.id_to_path[idx] = str(path)
            self.id_to_class[idx] = int(class_id)

        print(f"✅ Добавлено {len(paths)} векторов. Всего в индексе: {self.index.ntotal}")

    def search(self, query_embeddings: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Найти k ближайших соседей

        Args:
            query_embeddings: (num_queries, D) array
            k: количество соседей

        Returns:
            distances: (num_queries, k)
            indices: (num_queries, k) - ID в индексе
        """
        query_embeddings = query_embeddings.astype("float32", copy=False)
        faiss.normalize_L2(query_embeddings)

        distances, indices = self.index.search(query_embeddings, k)
        return distances, indices

    def save(self, path: Union[str, Path]) -> None:
        """Сохранить индекс и маппинги (id_to_path/id_to_class)"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(path))

        with open(str(path) + ".pkl", "wb") as f:
            pickle.dump(
                {"id_to_path": self.id_to_path, "id_to_class": self.id_to_class},
                f,
            )

        print(f"✅ Индекс сохранен: {path}")

    def load(self, path: Union[str, Path]) -> None:
        """Загрузить индекс и маппинги (id_to_path/id_to_class)"""
        path = Path(path)

        self.index = faiss.read_index(str(path))

        with open(str(path) + ".pkl", "rb") as f:
            data = pickle.load(f)

        self.id_to_path = data["id_to_path"]
        self.id_to_class = data["id_to_class"]

        print(f"✅ Индекс загружен: {path}")
