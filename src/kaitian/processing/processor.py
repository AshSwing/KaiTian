import json
from collections import OrderedDict
from pathlib import Path
from typing import Self
from uuid import uuid4

import joblib

from .__proto__ import ProcessorProto


class Processor[DataT]:
    """按注册顺序执行多个处理器.

    注册顺序即执行顺序. 每个处理器都必须保持 DataT 类型.
    保存时每个子处理器写入独立的 joblib 文件, 目录中同时记录执行顺序.
    加载时直接从目录恢复处理器集合, 不需要预先注册.
    """

    def __init__(self) -> None:
        self.processors: OrderedDict[str, ProcessorProto[DataT]] = OrderedDict()

    def register(
        self, processor: ProcessorProto[DataT], name: str | None = None
    ) -> Self:
        if name is None:
            while name is None or name in self.processors:
                name = f"{type(processor).__name__}_{uuid4().hex[:8]}"
        elif not name:
            raise ValueError("处理器名称不能为空")

        if "/" in name or "\\" in name or name in {".", ".."}:
            raise ValueError("处理器名称不能包含路径分隔符")

        if name in self.processors:
            raise ValueError(f"处理器名称已存在: {name}")

        self.processors[name] = processor
        return self

    def fit(self, data: DataT) -> Self:
        self.fit_transform(data)
        return self

    def fit_transform(self, data: DataT) -> DataT:
        current = data
        for name, processor in self.processors.items():
            try:
                current = processor.fit_transform(current)
            except Exception as error:
                raise RuntimeError(f"处理器 {name} 拟合转换失败: {error}") from error
        return current

    def transform(self, data: DataT) -> DataT:
        current = data
        for name, processor in self.processors.items():
            try:
                current = processor.transform(current)
            except Exception as error:
                raise RuntimeError(f"处理器 {name} 转换失败: {error}") from error
        return current

    def save(self, path: str | Path) -> None:
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        for name, processor in self.processors.items():
            joblib.dump(processor, directory / f"{name}.joblib")

        manifest = {"version": 1, "processors": list(self.processors)}
        (directory / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> Self:
        result = cls()
        directory = Path(path)
        manifest_path = directory / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"处理器清单不存在: {manifest_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        names = manifest["processors"]

        loaded: OrderedDict[str, ProcessorProto[DataT]] = OrderedDict()
        for name in names:
            loaded[name] = joblib.load(directory / f"{name}.joblib")
        result.processors = loaded
        return result
