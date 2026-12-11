import logging
import time
from typing import List

import numpy as np
from openai import OpenAI
from task_oriented_dataset_search.embedding.interface import BaseEmbedder

# from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


# class SentenceTransformerEmbedder(BaseEmbedder):
#     def __init__(
#         self,
#         model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
#         device: str | None = None,
#         batch_size: int = 32,
#     ):
#         logger.info(
#             f"Initializing SentenceTransformerEmbedder with model: {model_name}"
#         )
#         logger.debug(f"Device: {device or 'auto'}, Batch size: {batch_size}")
#         try:
#             self._model = SentenceTransformer(model_name, device=device)
#             self._dimension = self._model.get_sentence_embedding_dimension()
#             self.batch_size = batch_size
#             logger.info(
#                 f"SentenceTransformer model loaded successfully. Dimension: {self._dimension}"
#             )
#         except Exception as e:
#             logger.error(
#                 f"Failed to load SentenceTransformer model {model_name}: {e}",
#                 exc_info=True,
#             )
#             raise

#     def dimension(self) -> int:
#         return self._dimension

#     def embed(self, texts: List[str]) -> np.ndarray:
#         if not texts:
#             logger.warning("Embed called with an empty list of texts.")
#             return np.array([], dtype="float32").reshape(0, self._dimension)

#         logger.debug(f"Embedding {len(texts)} texts...")
#         start_time = time.time()

#         try:
#             embs = self._model.encode(
#                 texts,
#                 batch_size=self.batch_size,
#                 normalize_embeddings=True,
#                 show_progress_bar=False,
#             )
#             end_time = time.time()
#             logger.info(
#                 f"Finished embedding {len(texts)} texts in {end_time - start_time:.2f} seconds."
#             )
#             return embs.astype("float32")
#         except Exception as e:
#             logger.error(f"Failed during text embedding: {e}", exc_info=True)
#             raise


class OpenAIAPITextEmbedder(BaseEmbedder):
    MODEL_DEFAULTS = {
        "text-embedding-3-small": (1536, 100),
        "text-embedding-3-large": (3072, 100),
        "text-embedding-ada-002": (1536, 100),
        "text-embedding-v4": (1024, 10),
        "text-embedding-v3": (1024, 10),
        "text-embedding-v2": (1536, 10),
        "text-embedding-v1": (1536, 10),
    }

    def __init__(
        self,
        api_key: str,
        model_name: str = "text-embedding-3-small",
        api_base: str | None = None,
        batch_size: int | None = None,
        dimension: int | None = None,
    ):
        logger.info(f"Initializing OpenAIAPITextEmbedder with model: {model_name}")
        if not api_key:
            raise ValueError("OpenAI API key is required.")

        self._client = OpenAI(
            api_key=api_key, base_url=api_base, timeout=120.0, max_retries=5
        )
        self._model_name = model_name
        default_dim, default_batch = self.MODEL_DEFAULTS.get(
            model_name,
            (1536, 10 if (api_base and "dashscope" in api_base.lower()) else 100),
        )
        if dimension is not None:
            self._dimension = dimension
        else:
            if model_name not in self.MODEL_DEFAULTS:
                logger.warning(
                    f"Dimension for model '{model_name}' is not pre-defined. "
                    f"Defaulting to {default_dim}. Ensure this is correct for your model."
                )
            self._dimension = default_dim
        self.batch_size = batch_size if batch_size is not None else default_batch
        logger.info(
            f"OpenAIAPITextEmbedder model set to: {self._model_name}. "
            f"Dimension: {self._dimension}, Batch size: {self.batch_size}"
        )

    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            logger.warning("Embed called with an empty list of texts.")
            return np.array([], dtype="float32").reshape(0, self._dimension)

        all_embeddings: List[List[float]] = []
        num_texts = len(texts)

        logger.debug(
            f"Embedding {num_texts} texts using OpenAI model '{self._model_name}'..."
        )
        start_time_total = time.time()

        for i in range(0, num_texts, self.batch_size):
            batch_texts = texts[i : i + self.batch_size]
            processed_batch_texts = [
                (str(text).replace("\n", " ").strip() or " ") for text in batch_texts
            ]
            logger.debug(
                f"Processing batch {i//self.batch_size + 1}/{(num_texts - 1)//self.batch_size + 1} with {len(processed_batch_texts)} texts."
            )
            start_time_batch = time.time()

            try:
                response = self._client.embeddings.create(
                    input=processed_batch_texts,
                    model=self._model_name,
                )

                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)

                end_time_batch = time.time()
                logger.debug(
                    f"Batch {i//self.batch_size + 1} embedded in {end_time_batch - start_time_batch:.2f} seconds."
                )

            except Exception as e:
                logger.error(
                    f"Failed during OpenAI API text embedding for a batch: {e}",
                    exc_info=True,
                )
                raise

        end_time_total = time.time()
        logger.info(
            f"Finished embedding {num_texts} texts in {end_time_total - start_time_total:.2f} seconds using {self._model_name}."
        )

        arr = np.array(all_embeddings, dtype="float32")
        if arr.ndim == 2 and arr.shape[0] > 0:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.maximum(norms, 1e-12)
        return arr
