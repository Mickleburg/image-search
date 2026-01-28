# Image Search (CLIP + FAISS) + опциональный BLIP reranking

Проект для **поиска похожих товаров по изображению** (image-to-image retrieval):
1) извлекаем эмбеддинг изображения с помощью CLIP,
2) находим top‑K ближайших изображений в FAISS,
3) опционально переранжируем top‑K с помощью лёгкой VLM (BLIP).

Проект собран в формате «как для продакшена»: воспроизводимый пайплайн в ноутбуках + демо (CLI и web).

## Что внутри
- CLIP эмбеддинги (по умолчанию ViT-B-32, `pretrained=openai`).
- FAISS `IndexFlatL2` для точного поиска ближайших соседей.
- Ноутбуки: подготовка данных → эмбеддинги → построение индекса → оценка → абляции → reranking.
- Демо: `app/cli_search.py` и `app/gradio_demo.py`.

## Важные инженерные моменты
- **Индексы**
  - Во всех ноутбуках для экспериментов используется **test‑индекс**: `data/indices/faiss_flat_l2_test.index`.
  - В web-демо (`app/gradio_demo.py`) используется **train‑индекс**: `data/indices/faiss_flat_l2_train.index`.
- **Исключение self‑match**
  - В метриках/абляциях исключается самосовпадение (когда запрос находит сам себя), иначе Recall@K будет завышен.
- **Почему BLIP, а не «тяжёлая» VLM**
  - Попытка загрузить крупную VLM (уровня 7B, например LLaVA) на ноутбуке с ~7.5 GiB RAM приводила к исчерпанию памяти.
  - Поэтому для reranking используется BLIP (`gospacedev/blip-image-captioning-base-bf16`) как компромисс по ресурсам.

## Железо, на котором получены результаты
- CPU: 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz
- GPU: Intel Iris Xe (integrated)
- RAM: 7.5 GiB (+ swap)

## Результаты

### Абляции (notebooks/06_ablations.ipynb, 200 запросов)
Все метрики ниже считаются **без self‑match**.

**Скорость поиска vs K (FAISS search)**

| K | avg_time_per_query_ms | total_time_sec |
|---:|----------------------:|---------------:|
| 1  | 0.2295 | 0.0459 |
| 5  | 0.2147 | 0.0429 |
| 10 | 0.2160 | 0.0432 |
| 20 | 0.2160 | 0.0432 |
| 50 | 0.2194 | 0.0439 |

**Recall@K vs K**

| K | Recall@K |
|---:|--------:|
| 1  | 0.555 |
| 5  | 0.715 |
| 10 | 0.750 |
| 20 | 0.795 |
| 50 | 0.865 |

**Влияние предварительной обработки запроса (прямое vs jpeg-перекодирование)**

| Вариант | Recall@1 | Recall@5 | Recall@10 |
|--------|---------:|---------:|----------:|
| прямое (кодирование из исходного файла) | 0.555 | 0.715 | 0.750 |
| jpeg-перекодирование (PIL → сохранить JPEG → кодировать) | 0.490 | 0.650 | 0.685 |

Файл с абляциями сохраняется в `results/ablations_*.json`.

### Оценка (notebooks/04_evaluation.ipynb)
В `results/metrics_baseline.json` сохраняются метрики на выборке из test split (по умолчанию в ноутбуке берётся 1000 запросов).

## Архитектура

```text
Query image
  → [CLIP encoder] → embedding
  → [FAISS IndexFlatL2] → top‑K кандидатов
  → (опционально) [BLIP caption + text similarity] → rerank
  → финальная выдача
```

## Как запустить

### Установка окружения

```bash
conda env create -f environment.yml
conda activate image-search
```

### Запуск пайплайна (ноутбуки)
Запускать по порядку:

```bash
jupyter notebook notebooks/01_data_preparation.ipynb
jupyter notebook notebooks/02_embedding_generation.ipynb
jupyter notebook notebooks/03_index_building.ipynb
jupyter notebook notebooks/04_evaluation.ipynb
jupyter notebook notebooks/06_ablations.ipynb
jupyter notebook notebooks/05_vlm_reranking.ipynb
```

### Демо

**CLI**
```bash
python app/cli_search.py --image path/to/image.jpg --k 5
```

**Web**
```bash
python app/gradio_demo.py
# откроется http://127.0.0.1:7860
```

## Структура проекта

```text
.
├── app/
│   ├── cli_search.py
│   └── gradio_demo.py
├── data/
│   ├── indices/                 # *.index + *.pkl
│   ├── processed/               # embeddings_*.npy, valid_paths_*.txt
│   ├── raw/                     # dataset
│   └── metadata.csv
├── notebooks/                   # 01..06
├── results/                     # metrics + ablations + примеры
└── src/                         # embeddings/indexing/metrics/vlm_ranker
```
