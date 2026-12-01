from abc import ABC, abstractmethod
from pathlib import Path
from typing import Self


class ProcessorProto[DataT](ABC):
    """定义可注册处理器的生命周期契约.

    DataT 是处理器接收和返回的数据类型. fit 学习状态, transform 保持输入输出同类型.
    fit_transform 提供默认组合流程, save 和 load 负责持久化.
    """

    @abstractmethod
    def fit(self, data: DataT) -> Self:
        raise NotImplementedError

    @abstractmethod
    def transform(self, data: DataT) -> DataT:
        raise NotImplementedError

    def fit_transform(self, data: DataT) -> DataT:
        return self.fit(data).transform(data)

    @abstractmethod
    def save(self, path: str | Path) -> None:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> Self:
        raise NotImplementedError


__all__ = ["ProcessorProto"]
