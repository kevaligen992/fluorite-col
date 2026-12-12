"""Public facade for fluorite flotation pulp sharding and windowing."""

from fluorite_col.pulp_sharding.contracts import (
    CellShard,
    MicrobatchSlice,
    PulpSample,
    ShardingReport,
    ShiftWindowSpec,
    WindowBoundaryError,
)
from fluorite_col.pulp_sharding.service import PulpShardingService

__all__ = [
    "CellShard",
    "MicrobatchSlice",
    "PulpSample",
    "PulpShardingService",
    "ShardingReport",
    "ShiftWindowSpec",
    "WindowBoundaryError",
]
