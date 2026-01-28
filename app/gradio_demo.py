# app/gradio_demo.py
import sys
from pathlib import Path

# Важно добавить корень проекта до "from src..."
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tempfile
import pandas as pd
import gradio as gr
from PIL import Image

from src.embeddings import EmbeddingGenerator
from src.indexing import FAISSIndexer


print("⏳ Инициализация моделей...")
generator = EmbeddingGenerator(model_name="ViT-B-32")
indexer = FAISSIndexer()
indexer.load("data/indices/faiss_flat_l2_train.index")
print("✅ Готово!")


def _resolve_index_path(p: str) -> Path:
    """indexer.id_to_path может хранить относительный путь -> приведём к абсолютному."""
    pp = Path(p)
    if pp.is_absolute():
        return pp
    return (PROJECT_ROOT / pp).resolve()


def search_image(image, k=5):
    """Поиск похожих товаров"""
    if image is None:
        empty_df = pd.DataFrame(columns=["rank", "path", "class_id", "distance"])
        return [], empty_df

    tmp_path = None
    try:
        # 1) Сохраняем query во временный файл
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            image.save(tmp.name)
            tmp_path = tmp.name

        # 2) Эмбеддинг + поиск
        query_emb, _ = generator.generate_embeddings([tmp_path], batch_size=1)
        distances, indices = indexer.search(query_emb, k=int(k))

        # 3) Галерея + таблица
        gallery_items = []
        rows = []

        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0]), 1):
            idx = int(idx)
            dist = float(dist)

            path_str = indexer.id_to_path[idx]
            class_id = indexer.id_to_class[idx]

            img_path = _resolve_index_path(path_str)

            # Галерея
            if img_path.exists():
                img = Image.open(img_path).convert("RGB")
            else:
                img = Image.new("RGB", (256, 256), (240, 240, 240))
            caption = f"#{rank} | class={class_id} | dist={dist:.4f}"
            gallery_items.append((img, caption))

            # Таблица
            rows.append(
                {"rank": rank, "path": path_str, "class_id": int(class_id), "distance": dist}
            )

        df = pd.DataFrame(rows, columns=["rank", "path", "class_id", "distance"])
        return gallery_items, df

    except Exception as e:
        err_df = pd.DataFrame([{"rank": None, "path": f"ERROR: {e}", "class_id": None, "distance": None}])
        return [], err_df

    finally:
        if tmp_path is not None:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                pass


with gr.Blocks(title="Image Search Demo") as demo:
    gr.Markdown("# Поиск похожих товаров по фото")
    gr.Markdown("Загрузите изображение и получите топ-K похожих товаров из датасета")

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(label="Загрузить изображение", type="pil")
            k_slider = gr.Slider(1, 20, value=5, step=1, label="Количество результатов")
            search_btn = gr.Button("Найти похожие", variant="primary")

        with gr.Column():
            results_gallery = gr.Gallery(
                label="Результаты (картинки)",
                columns=5,
                height="auto",
                preview=True,
            )

    results_table = gr.Dataframe(
        label="Результаты (таблица)",
        headers=["rank", "path", "class_id", "distance"],
        datatype=["number", "str", "number", "number"],
        interactive=False,
        row_count=10,
        col_count=(4, "fixed"),
    )

    search_btn.click(
        fn=search_image,
        inputs=[image_input, k_slider],
        outputs=[results_gallery, results_table],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
