"""Reusable Contriever/FAISS corpus index for formal case preparation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Iterable, Sequence

import numpy as np

from sstar.attack.corpus import CorpusStore, iter_corpus


class ContrieverIndex:
    def __init__(self, *, model_path: Path, cache_dir: Path, device: str,
                 normalized: bool, cache_prefix: str = "", dataset: str = "",
                 max_length: int = 512):
        self.model_path = str(model_path)
        self.cache_dir = Path(cache_dir)
        self.device = device
        self.normalized = bool(normalized)
        self.cache_prefix = str(cache_prefix)
        self.dataset = str(dataset)
        self.max_length = int(max_length)
        self._model = self._tokenizer = self._index = self._store = None

    def _load_model(self):
        if self._model is None:
            from sstar.attack.vendor.contriever import load_retriever
            model, tokenizer, _ = load_retriever(self.model_path)
            self._model = model.to(self.device).eval()
            self._tokenizer = tokenizer

    def _encode(self, texts: Sequence[str], batch_size: int) -> np.ndarray:
        import torch
        self._load_model()
        values = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                encoded = self._tokenizer(
                    list(texts[start:start + batch_size]), padding=True,
                    truncation=True, max_length=self.max_length, return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                embedding = self._model(**encoded, normalize=self.normalized)
                values.append(embedding.detach().cpu().float().numpy())
        if not values:
            return np.empty((0, 0), dtype=np.float32)
        return np.concatenate(values).astype(np.float32, copy=False)

    def _embedding_dimension(self) -> int:
        """Read the local model dimension without loading model weights."""
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(self.model_path, local_files_only=True)
        dimension = getattr(config, "projection_dim", None)
        if dimension is None:
            dimension = getattr(config, "hidden_size", None)
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("cannot determine Contriever embedding dimension")
        return dimension

    @staticmethod
    def _required_cache_bytes(
        document_count: int, embedding_dim: int, corpus_size: int
    ) -> int:
        # IndexFlatIP stores one float32 vector per document. SQLite generally
        # needs at least the source corpus size; retain headroom for its pages,
        # the FAISS header, and filesystem variance.
        index_bytes = document_count * embedding_dim * np.dtype(np.float32).itemsize
        sqlite_bytes = int(corpus_size * 1.25)
        reserve_bytes = max(1 << 30, int((index_bytes + sqlite_bytes) * 0.05))
        return index_bytes + sqlite_bytes + reserve_bytes

    def _preflight_storage(self, corpus_path: Path) -> tuple[int, int]:
        document_count = sum(1 for _ in iter_corpus(corpus_path))
        if document_count == 0:
            raise ValueError("BEIR corpus is empty")
        embedding_dim = self._embedding_dimension()
        required = self._required_cache_bytes(
            document_count, embedding_dim, Path(corpus_path).stat().st_size
        )
        free = shutil.disk_usage(self.cache_dir).free
        if free < required:
            gib = 1 << 30
            raise OSError(
                "insufficient disk space for Contriever cache before encoding: "
                f"documents={document_count}, dimension={embedding_dim}, "
                f"required_at_least={required / gib:.2f} GiB, "
                f"available={free / gib:.2f} GiB, cache_dir={self.cache_dir}"
            )
        return document_count, embedding_dim

    def build(self, corpus_path: Path, *, batch_size: int) -> None:
        import faiss
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        index_path, store_path, meta_path = self._paths()
        temporary_index_path = index_path.with_name(index_path.name + ".building")
        if index_path.exists() and store_path.exists() and meta_path.exists():
            return
        if any(path.exists() for path in (
            index_path, store_path, meta_path, temporary_index_path
        )):
            # Only these three known cache artifacts are removed. A failed first
            # build commonly leaves corpus.sqlite before the final index is written.
            for path in (index_path, store_path, meta_path, temporary_index_path):
                path.unlink(missing_ok=True)
        expected_count, expected_dimension = self._preflight_storage(corpus_path)
        store = CorpusStore.create(store_path)
        try:
            index = None
            pending_texts, pending_rows = [], []
            position = 0
            for doc_id, title, text in iter_corpus(corpus_path):
                pending_rows.append((position, doc_id, title, text))
                pending_texts.append(f"{title} {text}" if title else text)
                position += 1
                if len(pending_texts) < batch_size:
                    continue
                embeddings = self._encode(pending_texts, batch_size)
                if index is None:
                    index = faiss.IndexFlatIP(embeddings.shape[1])
                index.add(embeddings)
                store.add_many(pending_rows)
                pending_texts, pending_rows = [], []
            if pending_texts:
                embeddings = self._encode(pending_texts, batch_size)
                if index is None:
                    index = faiss.IndexFlatIP(embeddings.shape[1])
                index.add(embeddings)
                store.add_many(pending_rows)
            if index is None:
                raise ValueError("BEIR corpus is empty")
            if index.ntotal != expected_count or index.d != expected_dimension:
                raise ValueError(
                    "Contriever index dimensions differ from storage preflight"
                )
            faiss.write_index(index, str(temporary_index_path))
            os.replace(temporary_index_path, index_path)
            meta_path.write_text(json.dumps({
                "dataset": self.dataset,
                "document_count": int(index.ntotal),
                "embedding_dim": int(index.d),
                "score_function": "dot",
                "normalized": self.normalized,
            }, indent=2) + "\n", encoding="utf-8")
        except BaseException:
            temporary_index_path.unlink(missing_ok=True)
            raise
        finally:
            store.close()

    def load(self):
        import faiss
        index_path, store_path, meta_path = self._paths()
        self._index = faiss.read_index(str(index_path))
        self._store = CorpusStore(store_path)
        meta = json.loads(meta_path.read_text("utf-8"))
        if self._index.ntotal != meta["document_count"] or self._store.count() != meta["document_count"]:
            raise ValueError("Contriever index and corpus store counts differ")
        if meta.get("score_function") != "dot" or bool(meta.get("normalized")) != self.normalized:
            raise ValueError("Contriever cache settings do not match the selected cache name")

    def _paths(self):
        from sstar.core.artifacts import artifact
        label=self.cache_prefix.replace("__","-") or self.dataset or "corpus"
        return (artifact(self.cache_dir,"attack","index",label,ext="faiss"),
                artifact(self.cache_dir,"attack","corpus",label,ext="sqlite"),
                artifact(self.cache_dir,"attack","cache",label,ext="json"))

    def search(self, questions: Sequence[str], *, depth: int, batch_size: int) -> list[list[dict]]:
        if self._index is None:
            self.load()
        queries = self._encode(questions, batch_size)
        if queries.shape[1] != self._index.d:
            raise ValueError("query embedding dimension does not match index")
        scores, positions = self._index.search(queries, int(depth))
        rows = []
        for query_scores, query_positions in zip(scores, positions):
            valid = [(float(score), int(position)) for score, position in zip(query_scores, query_positions) if position >= 0]
            documents = self._store.documents([position for _, position in valid])
            for rank, (document, (score, _)) in enumerate(zip(documents, valid)):
                document.update({"score": score, "rank": rank, "source": "clean"})
            rows.append(documents)
        return rows

    def score_texts(self, question: str, texts: Sequence[str], *, batch_size: int) -> list[float]:
        query = self._encode([question], 1)[0]
        documents = self._encode(list(texts), batch_size)
        return [float(value) for value in documents @ query]

    def score_text_groups(
        self, questions: Sequence[str], text_groups: Sequence[Sequence[str]], *,
        batch_size: int,
    ) -> list[list[float]]:
        """Score many per-query poison groups in two batched encoding passes."""
        if len(questions) != len(text_groups):
            raise ValueError("questions and poison text groups must align")
        lengths = [len(group) for group in text_groups]
        if any(length == 0 for length in lengths):
            raise ValueError("poison text groups must be non-empty")
        query_vectors = self._encode(list(questions), batch_size)
        flat_texts = [text for group in text_groups for text in group]
        document_vectors = self._encode(flat_texts, batch_size)
        output, offset = [], 0
        for query_vector, length in zip(query_vectors, lengths):
            group_vectors = document_vectors[offset:offset + length]
            output.append([float(value) for value in group_vectors @ query_vector])
            offset += length
        return output

