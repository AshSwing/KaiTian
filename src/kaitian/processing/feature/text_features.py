from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Self

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from .__proto__ import FeatureProto

type TextSample = str | Sequence[str] | Mapping[str, Sequence[str]]


@dataclass(frozen=True, slots=True)
class SparseTextFeature:
    """保存按样本排列的文本和已经生成的稀疏特征.

    texts 的最外层顺序对应样本顺序. 每个样本可以是单段文本,
    一组文本, 或字段名到文本组的映射. features 的行数必须与样本数一致.
    with_features 返回包含新特征的新对象.
    """

    texts: list[TextSample]
    features: csr_matrix
    feature_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.texts:
            raise ValueError("文本样本不能为空")

        for sample in self.texts:
            if isinstance(sample, str):
                continue
            if isinstance(sample, Mapping):
                for field, parts in sample.items():
                    if not isinstance(field, str):
                        raise TypeError("文本字段名必须是字符串")
                    if isinstance(parts, (str, bytes)) or not isinstance(
                        parts, Sequence
                    ):
                        raise TypeError(f"文本字段 {field} 必须是字符串序列")
                    if any(not isinstance(part, str) for part in parts):
                        raise TypeError(f"文本字段 {field} 的元素必须是字符串")
                continue
            if isinstance(sample, (bytes, bytearray)) or not isinstance(
                sample, Sequence
            ):
                raise TypeError("每个文本样本必须是字符串, 字符串序列或字段映射")
            if any(not isinstance(part, str) for part in sample):
                raise TypeError("文本样本中的每个元素必须是字符串")

        if self.features.shape[0] != self.height:
            raise ValueError("特征行数必须与文本样本数一致")
        if len(self.feature_names) != self.width:
            raise ValueError("特征名称数量必须与特征列数一致")

    @property
    def height(self) -> int:
        return len(self.texts)

    @property
    def width(self) -> int:
        return self.features.shape[1]

    def __len__(self) -> int:
        return self.height

    @classmethod
    def from_texts(cls, texts: Sequence[TextSample]) -> Self:
        if isinstance(texts, (str, bytes)):
            raise TypeError("texts 必须由样本组成")
        return cls(
            texts=list(texts),
            features=csr_matrix((len(texts), 0), dtype=np.float32),
            feature_names=(),
        )

    @classmethod
    def from_stream(
        cls,
        stream: pl.LazyFrame,
        columns: str | Sequence[str] = "text",
    ) -> Self:
        """从 LazyFrame 中只读取指定文本列并构建稀疏文本特征."""
        selected = [columns] if isinstance(columns, str) else list(columns)
        if not selected:
            raise ValueError("至少需要一个文本列")
        missing = set(selected) - set(stream.collect_schema().names())
        if missing:
            raise ValueError(f"缺少文本列: {sorted(missing)}")

        frame = stream.select(selected).collect()
        values = [frame[column].to_list() for column in selected]
        samples: list[TextSample]
        if len(selected) == 1:
            samples = values[0]
        else:
            samples = [
                {column: (value,) for column, value in zip(selected, row, strict=True)}
                for row in zip(*values, strict=True)
            ]

        return cls(
            texts=samples,
            features=csr_matrix((frame.height, 0), dtype=np.float32),
            feature_names=(),
        )

    def with_features(
        self,
        features: csr_matrix,
        feature_names: tuple[str, ...],
    ) -> Self:
        if features.shape[0] != self.height:
            raise ValueError("特征行数必须与文本样本数一致")
        if len(feature_names) != features.shape[1]:
            raise ValueError("特征名称数量必须与特征列数一致")

        combined = (
            hstack([self.features, features], format="csr")
            if self.width
            else features.tocsr()
        )
        return replace(
            self,
            features=combined,
            feature_names=self.feature_names + feature_names,
        )


class TfidfFeatureEngineer(FeatureProto[SparseTextFeature]):
    analyzer: Literal["word", "char"]
    ngram_range: tuple[int, int]
    max_features: int
    token_pattern: str | None = None

    def __init__(
        self,
        text_field: str | None = None,
        separator: str = " ",
        min_df: int = 2,
        norm: Literal["l1", "l2"] | None = "l2",
        sublinear_tf: bool = True,
        dtype: Any = np.float32,
    ) -> None:
        self.text_field = text_field
        self.separator = separator
        self.min_df = min_df
        self.norm = norm
        self.sublinear_tf = sublinear_tf
        self.dtype = dtype
        self.vectorizer: TfidfVectorizer | None = None

    @property
    def feature_names(self) -> tuple[str, ...]:
        if self.vectorizer is None:
            return ()
        return tuple(
            f"{self.name}__{name}" for name in self.vectorizer.get_feature_names_out()
        )

    def fit(self, data: SparseTextFeature) -> Self:
        vectorizer_options: dict[str, Any] = {
            "analyzer": self.analyzer,
            "ngram_range": self.ngram_range,
            "lowercase": False,
            "strip_accents": None,
            "min_df": self.min_df,
            "max_features": self.max_features,
            "sublinear_tf": self.sublinear_tf,
            "norm": self.norm,
            "dtype": self.dtype,
        }
        if self.token_pattern is not None:
            vectorizer_options["token_pattern"] = self.token_pattern

        self.vectorizer = TfidfVectorizer(**vectorizer_options)
        self.vectorizer.fit(self._get_texts(data))
        return self

    def transform(self, data: SparseTextFeature) -> SparseTextFeature:
        if self.vectorizer is None:
            raise RuntimeError(f"特征 {self.name} 尚未拟合")

        features = self.vectorizer.transform(self._get_texts(data))
        return data.with_features(features, self.feature_names)

    def _get_texts(self, data: SparseTextFeature) -> list[str]:
        documents = []
        for sample in data.texts:
            if isinstance(sample, str):
                documents.append(sample)
                continue
            if isinstance(sample, Mapping):
                fields = (
                    [self.text_field] if self.text_field is not None else list(sample)
                )
                parts = []
                for field in fields:
                    if field not in sample:
                        raise ValueError(f"缺少文本字段: {field}")
                    parts.extend(sample[field])
                documents.append(self.separator.join(parts))
                continue
            documents.append(self.separator.join(sample))
        return documents


class WordTfidfFeatureEngineer(TfidfFeatureEngineer):
    name = "word"
    analyzer = "word"
    ngram_range = (1, 2)
    max_features = 40_000
    token_pattern = r"(?u)\b\w+\b"


class CharTfidfFeatureEngineer(TfidfFeatureEngineer):
    name = "char"
    analyzer = "char"
    ngram_range = (3, 5)
    max_features = 100_000


__all__ = [
    "CharTfidfFeatureEngineer",
    "SparseTextFeature",
    "TextSample",
    "TfidfFeatureEngineer",
    "WordTfidfFeatureEngineer",
]
