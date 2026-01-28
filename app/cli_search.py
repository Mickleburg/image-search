# app/cli_search.py
from pathlib import Path
import sys

# Добавляем корень проекта (где лежит src/ и data/) в sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import click

from src.embeddings import EmbeddingGenerator
from src.indexing import FAISSIndexer


@click.command()
@click.option("--image", required=True, help="Путь к изображению")
@click.option("--k", default=5, type=int, help="Количество результатов")
@click.option(
    "--index-path",
    default="data/indices/faiss_flat_l2_train.index",
    help="Путь к FAISS индексу",
)
def search(image: str, k: int, index_path: str) -> None:
    """
    Найти похожие товары по изображению.

    Пример:
        python app/cli_search.py --image test.jpg --k 5
        python app/cli_search.py --image data/raw/online_products/test/1.jpg --k 10
    """
    if not Path(image).exists():
        click.echo(f"❌ Файл {image} не найден")
        return

    try:
        indexer = FAISSIndexer()
        indexer.load(index_path)

        generator = EmbeddingGenerator()
        query_emb, _ = generator.generate_embeddings([image], batch_size=1)

        distances, indices = indexer.search(query_emb, k=k)

        click.echo(f"\n🔍 Поиск похожих товаров (топ-{k})")
        click.echo("-" * 80)
        click.echo(f"{'Ранг':<6} {'Путь':<50} {'Расстояние':<12}")
        click.echo("-" * 80)

        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0]), 1):
            path = indexer.id_to_path[int(idx)]
            class_id = indexer.id_to_class[int(idx)]
            click.echo(f"{rank:<6} {path:<50} {dist:<12.4f}")

        click.echo("-" * 80 + "\n")

    except FileNotFoundError:
        click.echo(f"❌ Индекс не найден по пути: {index_path}")
    except Exception as e:
        click.echo(f"❌ Ошибка: {e}")


if __name__ == "__main__":
    search()
