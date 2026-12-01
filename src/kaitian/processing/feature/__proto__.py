from abc import ABC, abstractmethod
from typing import Self


class FeatureProto[DataT](ABC):
    """定义原子特征的契约.

    原子特征从 DataT 学习参数, 并将特征写回同一个 DataT.
    feature_names 记录该特征产生的列名. 具体特征只负责自己的 fit 和 transform.
    """

    name: str

    @property
    @abstractmethod
    def feature_names(self) -> tuple[str, ...]:
        raise NotImplementedError

    @abstractmethod
    def fit(self, data: DataT) -> Self:
        raise NotImplementedError

    @abstractmethod
    def transform(self, data: DataT) -> DataT:
        raise NotImplementedError

    def fit_transform(self, data: DataT) -> DataT:
        return self.fit(data).transform(data)


__all__ = ["FeatureProto"]
