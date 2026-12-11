import logging
import os
from pathlib import Path
import shutil
import tempfile
import faiss
import numpy as np

logger = logging.getLogger(__name__)


def read_faiss_index(path: str) -> faiss.Index:
    path_str = str(path)
    if path_str.isascii():
        return faiss.read_index(path_str)
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".index")
    os.close(tmp_fd)
    try:
        shutil.copy2(path_str, tmp_path)
        return faiss.read_index(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def write_faiss_index(index: faiss.Index, path: str) -> None:
    path_str = str(path)
    os.makedirs(os.path.dirname(path_str) or ".", exist_ok=True)
    if path_str.isascii():
        faiss.write_index(index, path_str)
        return
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".index")
    os.close(tmp_fd)
    try:
        faiss.write_index(index, tmp_path)
        shutil.copy2(tmp_path, path_str)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


class FaissIndexer:
    def __init__(self, dimension: int, index_path: str):
        self.dimension = dimension
        self.index_path = index_path
        logger.info(
            f"Initializing FaissIndexer with dimension {dimension} and path {index_path}"
        )
        if os.path.exists(self.index_path):
            self.index = read_faiss_index(self.index_path)
        else:
            self.index = faiss.IndexIDMap(faiss.IndexFlatIP(self.dimension))

    @staticmethod
    def hex_to_int64(hex_id: str) -> np.int64:
        return np.int64(int(hex_id, 16) & ((1 << 63) - 1))

    def add(self, ids: np.ndarray, embeddings: np.ndarray) -> None:
        try:
            assert ids.dtype == np.int64
            assert embeddings.dtype == np.float32
            self.index.add_with_ids(embeddings, ids)
            logger.debug(
                f"Successfully added embeddings. Index now contains {self.index.ntotal} vectors."
            )
        except Exception as e:
            logger.error(f"Failed to add embeddings to Faiss index: {e}", exc_info=True)
            raise

    def save(self) -> None:
        try:
            write_faiss_index(self.index, self.index_path)
            logger.debug(
                f"Faiss index saved successfully. ({self.index.ntotal} vectors)"
            )
        except Exception as e:
            logger.error(f"Failed to save Faiss index: {e}", exc_info=True)
            raise
