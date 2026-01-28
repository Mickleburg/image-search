# src/data_loader.py
from __future__ import annotations

from pathlib import Path
import urllib.request
import zipfile

import pandas as pd
from tqdm import tqdm


class DatasetLoader:
    def __init__(self, project_root: str | Path | None = None):
        """
        Всегда используем <project_root>/data/raw независимо от CWD ноутбука.
        project_root можно передать явно, иначе пытаемся найти автоматически.
        """
        self.project_root = Path(project_root).resolve() if project_root else self._find_project_root()
        self.data_dir = self.project_root / "data" / "raw"
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # хотим data/raw/online_products
        self.dataset_dir = self.data_dir / "online_products"

        # SOP archive
        self.download_url = "ftp://cs.stanford.edu/cs/cvgl/Stanford_Online_Products.zip"
        self.archive_path = self.data_dir / "Stanford_Online_Products.zip"

    def _find_project_root(self) -> Path:
        """
        Ищем корень проекта вверх по дереву:
        считаем корнем директорию, где есть папка src/ (и обычно notebooks/).
        """
        start_points = []
        # 1) якорь от файла модуля (самый надежный, если запускаете именно src/data_loader.py)
        try:
            start_points.append(Path(__file__).resolve())
        except NameError:
            pass
        # 2) fallback от cwd (если вдруг __file__ недоступен)
        start_points.append(Path.cwd().resolve())

        for start in start_points:
            for parent in [start] + list(start.parents):
                if (parent / "src").is_dir():
                    return parent
        raise RuntimeError(
            "Не смог найти корень проекта (папку с src/). "
            "Передай project_root явно: DatasetLoader(project_root='...')"
        )

    # -------- Download with progress --------
    def _download_with_progress(self, url: str, dst_path: Path, chunk_size=1024 * 1024):
        with urllib.request.urlopen(url) as resp:
            total = int(resp.headers.get("Content-Length", 0) or 0)
            with open(dst_path, "wb") as f, tqdm(
                total=total, unit="B", unit_scale=True, desc="Downloading"
            ) as pbar:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    pbar.update(len(chunk))

    # -------- Extract with progress (bytes) --------
    def _extract_zip_with_progress(self, zip_path: Path, extract_to: Path):
        extract_to = extract_to.resolve()
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.infolist()
            total_bytes = sum(getattr(m, "file_size", 0) for m in members)

            with tqdm(total=total_bytes, unit="B", unit_scale=True, desc="Extracting") as pbar:
                for m in members:
                    if m.is_dir():
                        zf.extract(m, extract_to)
                        continue

                    out_path = (extract_to / m.filename).resolve()
                    if not str(out_path).startswith(str(extract_to)):
                        raise RuntimeError(f"Unsafe zip path: {m.filename}")

                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(m, "r") as src, open(out_path, "wb") as dst:
                        while True:
                            chunk = src.read(1024 * 1024)
                            if not chunk:
                                break
                            dst.write(chunk)
                            pbar.update(len(chunk))

    def download_stanford_products(self, force_download: bool = False, force_extract: bool = False):
        """
        1) Скачивает ZIP в <project_root>/data/raw (если его нет или force_download=True)
        2) Распаковывает и приводит к <project_root>/data/raw/online_products
        """
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # 1) download (skip if exists and valid zip)
        if self.archive_path.exists() and zipfile.is_zipfile(self.archive_path) and not force_download:
            print(f"ℹ️ ZIP уже скачан: {self.archive_path}")
        else:
            if self.archive_path.exists() and not zipfile.is_zipfile(self.archive_path):
                print("⚠️ Найден файл, но он не является валидным ZIP — перекачиваю.")
            self._download_with_progress(self.download_url, self.archive_path)

        if not zipfile.is_zipfile(self.archive_path):
            with open(self.archive_path, "rb") as f:
                head = f.read(200)
            raise RuntimeError(
                "Файл не является ZIP-архивом. "
                f"Первые байты: {head!r}"
            )

        # 2) extract (skip if already extracted)
        if self.dataset_dir.exists() and not force_extract:
            print(f"ℹ️ Уже распаковано: {self.dataset_dir}")
            return

        print("Распаковка (может быть долго)...")
        self._extract_zip_with_progress(self.archive_path, self.data_dir)

        extracted = self.data_dir / "Stanford_Online_Products"
        if not extracted.exists():
            raise FileNotFoundError(f"После распаковки не найдена папка {extracted}")

        # привести к имени online_products
        if self.dataset_dir.exists():
            raise FileExistsError(f"{self.dataset_dir} уже существует. Удали её или запусти с force_extract=True.")
        extracted.rename(self.dataset_dir)

        print(f"✅ Готово: {self.dataset_dir}")

    def prepare_metadata(self):
        """
        Делает <project_root>/data/metadata.csv как в плане:
          image_path (относительно data/raw), class_id, split [file:1]
        """
        train_txt = self.dataset_dir / "Ebay_train.txt"
        test_txt = self.dataset_dir / "Ebay_test.txt"
        if not train_txt.exists() or not test_txt.exists():
            raise FileNotFoundError("Не найдены Ebay_train.txt / Ebay_test.txt (проверь распаковку).")

        def count_lines_minus_header(p: Path) -> int:
            # первые 2 строки служебные
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                return max(0, sum(1 for _ in f) - 2)

        total = count_lines_minus_header(train_txt) + count_lines_minus_header(test_txt)

        records = []
        with tqdm(total=total, desc="Building metadata", unit="line") as pbar:
            for split, txt_path in [("train", train_txt), ("test", test_txt)]:
                with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
                    for i, line in enumerate(f):
                        if i <= 1:
                            continue
                        parts = line.strip().split()
                        if len(parts) != 4:
                            pbar.update(1)
                            continue
                        image_id, class_id, super_class_id, rel_path = parts
                        img_path = self.dataset_dir / rel_path
                        records.append({
                            "image_path": str(img_path.relative_to(self.data_dir)),
                            "class_id": int(class_id),
                            "split": split,
                        })
                        pbar.update(1)

        df = pd.DataFrame(records)
        out_csv = self.project_root / "data" / "metadata.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)

        print(f"✅ metadata.csv: {out_csv}")
        print(f"  Всего: {len(df)} | train: {(df['split']=='train').sum()} | test: {(df['split']=='test').sum()}")
        return df
