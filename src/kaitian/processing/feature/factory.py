from collections import OrderedDict
from pathlib import Path
from typing import Self

import joblib

from ..__proto__ import ProcessorProto
from .__proto__ import FeatureProto


class FeaturesFactory[DataT](ProcessorProto[DataT]):
    """按注册顺序组合多个原子特征.

    FeaturesFactory 本身实现 ProcessorProto. fit 依次拟合并转换特征,
    transform 依次应用已拟合特征. feature_names 按顺序汇总所有输出列名.
    保存和加载均作用于完整工厂对象.
    """

    def __init__(self) -> None:
        self.features: OrderedDict[str, FeatureProto[DataT]] = OrderedDict()

    def register(self, feature: FeatureProto[DataT], name: str | None = None) -> Self:
        name = name or feature.name
        if not name:
            raise ValueError("特征名称不能为空")
        if name in self.features:
            raise ValueError(f"特征组已存在: {name}")

        self.features[name] = feature
        return self

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(
            output_name
            for feature in self.features.values()
            for output_name in feature.feature_names
        )

    def fit(self, data: DataT) -> Self:
        self.fit_transform(data)
        return self

    def fit_transform(self, data: DataT) -> DataT:
        current = data
        for name, feature in self.features.items():
            try:
                current = feature.fit_transform(current)
            except Exception as error:
                raise RuntimeError(f"特征组 {name} 拟合转换失败: {error}") from error
        return current

    def transform(self, data: DataT) -> DataT:
        current = data
        for name, feature in self.features.items():
            try:
                current = feature.transform(current)
            except Exception as error:
                raise RuntimeError(f"特征组 {name} 转换失败: {error}") from error
        return current

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        factory = joblib.load(path)
        if not isinstance(factory, cls):
            raise TypeError(f"文件 {path} 不是 {cls.__name__}")
        return factory


__all__ = ["FeaturesFactory"]
