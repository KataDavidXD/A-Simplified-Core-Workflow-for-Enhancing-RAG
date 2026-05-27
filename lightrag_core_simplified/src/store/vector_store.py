import base64
import struct

import numpy as np

from ..utils.json_file import save, load

_STORE_CACHE: dict[str, "VectorStore"] = {}


class VectorStore:
    @classmethod
    def get(cls, name: str, base_dir: str = "./exp_data") -> "VectorStore":
        """Return a cached VectorStore, loading from disk only on first access."""
        key = f"{base_dir}/{name}"
        if key not in _STORE_CACHE:
            _STORE_CACHE[key] = cls(name, base_dir=base_dir)
        return _STORE_CACHE[key]

    @classmethod
    def clear_cache(cls):
        _STORE_CACHE.clear()

    def __init__(self, name, base_dir="./exp_data"):
        self.path = f"{base_dir}/vdb_{name}.json"
        raw = load(self.path) or {}
        self.embedding_dim = raw.get("embedding_dim", None)
        self.vectors = self._decode_store(raw)

    def upsert(self, ids, vecs):
        for i, v in zip(ids, vecs):
            self.vectors[i] = [float(x) for x in v]

    def save(self):
        encoded = {key: self._encode_vector(value) for key, value in self.vectors.items()}
        save(self.path, encoded)

    @staticmethod
    def _encode_vector(vector):
        if not vector:
            return ""
        packed = struct.pack(f"<{len(vector)}f", *vector)
        return base64.b64encode(packed).decode("ascii")

    @staticmethod
    def _decode_vector(encoded):
        if not encoded:
            return []
        raw = base64.b64decode(encoded)
        if len(raw) % 4 != 0:
            raise ValueError("Corrupted vector payload: byte length is not divisible by 4.")
        count = len(raw) // 4
        return list(struct.unpack(f"<{count}f", raw))

    def _decode_store(self, raw_store):
        if "data" in raw_store and "matrix" in raw_store:
            return self._decode_nano_vectordb(raw_store)

        decoded = {}
        for key, value in raw_store.items():
            if isinstance(value, str):
                decoded[key] = self._decode_vector(value)
            elif isinstance(value, list):
                decoded[key] = [float(x) for x in value]
            elif isinstance(value, (int, float)):
                continue
            else:
                continue
        return decoded

    def _decode_nano_vectordb(self, raw_store):
        """Decode nano-vectordb format using numpy for speed."""
        dim = raw_store.get("embedding_dim", 0)
        items = raw_store.get("data", [])
        matrix_b64 = raw_store.get("matrix", "")

        if not dim or not items or not matrix_b64:
            return {}

        raw_bytes = base64.b64decode(matrix_b64)
        n = len(items)
        expected = n * dim * 4
        if len(raw_bytes) != expected:
            return {}

        matrix = np.frombuffer(raw_bytes, dtype="<f4").reshape(n, dim)
        decoded = {}
        for i, item in enumerate(items):
            item_id = item.get("__id__", f"item_{i}")
            decoded[item_id] = matrix[i].tolist()
        return decoded
