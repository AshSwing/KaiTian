from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Trainset[DataT]:
    dtrain: DataT
    dvalid: DataT


class DatasetProto[DataT](ABC):
    @abstractmethod
    def __iter__(self) -> Iterator[Trainset[DataT]]:
        raise NotImplementedError

    @abstractmethod
    def __len__(self) -> int:
        raise NotImplementedError
