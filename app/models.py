"""请求/响应模型。

预检范围：仅 SUM 语义的 all_reduce 与 broadcast 两种阻塞集合调用。
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


# ---------------------------------------------------------------- 请求模型

class Call(BaseModel):
    """单个阻塞集合通信调用（在各 rank 的清单中按执行顺序排列）。"""

    group_id: str = Field(description="该调用所属的进程组")
    op: Literal["all_reduce", "broadcast"] = Field(
        description="集合原语；all_reduce 仅覆盖 SUM 语义"
    )
    dtype: str = Field(min_length=1, description="数据类型，如 float32 / float16 / int64")
    numel: int = Field(gt=0, description="元素个数")
    src: Optional[int] = Field(
        default=None,
        description="broadcast 的源 rank（须为组成员，且全组一致）；all_reduce 不得填写",
    )

    @model_validator(mode="after")
    def _check_src(self) -> "Call":
        if self.op == "broadcast" and self.src is None:
            raise ValueError("broadcast 必须填写 src")
        if self.op == "all_reduce" and self.src is not None:
            raise ValueError("all_reduce 不接受 src 字段")
        return self


class ProcessGroup(BaseModel):
    """一个进程组及其成员 rank。"""

    group_id: str = Field(description="进程组标识，请求内唯一")
    ranks: list[int] = Field(min_length=1, description="成员 rank 列表")

    @model_validator(mode="after")
    def _check_unique(self) -> "ProcessGroup":
        if len(set(self.ranks)) != len(self.ranks):
            raise ValueError("组成员 rank 重复")
        return self


class RankTrace(BaseModel):
    """单个 rank 按执行顺序排列的阻塞调用清单。"""

    rank: int
    calls: list[Call] = Field(default_factory=list, description="按执行顺序排列")


# ---- /docs 中可直接选用的请求样例 ----

NORMAL_INTERLEAVE = {
    "groups": [
        {"group_id": "G1", "ranks": [0, 1]},
        {"group_id": "G2", "ranks": [1, 2]},
    ],
    "ranks": [
        {"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 1, "calls": [
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 2, "calls": [
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
        ]},
    ],
}

PARAM_MISMATCH = {
    "groups": [{"group_id": "G1", "ranks": [0, 1]}],
    "ranks": [
        {"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 1, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 2048},
        ]},
    ],
}

MISSING_MEMBER = {
    "groups": [{"group_id": "G1", "ranks": [0, 1, 2]}],
    "ranks": [
        {"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 1, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 2, "calls": []},
    ],
}

CROSS_GROUP_DEADLOCK = {
    "groups": [
        {"group_id": "G1", "ranks": [0, 1]},
        {"group_id": "G2", "ranks": [1, 2]},
        {"group_id": "G3", "ranks": [0, 2]},
        {"group_id": "G4", "ranks": [3, 4]},
    ],
    "ranks": [
        {"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
            {"group_id": "G3", "op": "broadcast", "dtype": "float32", "numel": 256, "src": 0},
        ]},
        {"rank": 1, "calls": [
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 2, "calls": [
            {"group_id": "G3", "op": "broadcast", "dtype": "float32", "numel": 256, "src": 0},
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
        ]},
        {"rank": 3, "calls": [
            {"group_id": "G4", "op": "all_reduce", "dtype": "float16", "numel": 128},
        ]},
        {"rank": 4, "calls": [
            {"group_id": "G4", "op": "all_reduce", "dtype": "float16", "numel": 128},
        ]},
    ],
}


class PrecheckRequest(BaseModel):
    """预检请求：各进程组成员 + 各 rank 按执行顺序排列的阻塞调用清单。"""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"summary": "正常交错：两组交错，全部完成", "value": NORMAL_INTERLEAVE},
                {"summary": "参数不符：numel 不一致", "value": PARAM_MISMATCH},
                {"summary": "成员漏调：rank 2 未调用 G1", "value": MISSING_MEMBER},
                {"summary": "跨组互等：0→1→2→0 等待环，G4 照常完成", "value": CROSS_GROUP_DEADLOCK},
            ]
        }
    )

    groups: list[ProcessGroup] = Field(min_length=1, description="进程组及成员")
    ranks: list[RankTrace] = Field(
        default_factory=list,
        description="各 rank 的阻塞调用清单；未提交的组成员按空清单处理",
    )


class NumelModification(BaseModel):
    """一处 numel 改动：把指定 rank 清单中从 0 开始的第 call_index 个调用的 numel 改掉。"""

    rank: int = Field(description="被改调用所在的 rank")
    call_index: int = Field(ge=0, description="该 rank 清单里的调用下标（从 0 开始）")
    numel: int = Field(gt=0, description="改后的元素个数")


BATCH_CHAIN_FIX = {
    "summary": "批量：改 numel 解开跨组等待链；另含独立组只重算自己",
    "value": {
        # 原清单：rank2 在 G2 的 numel=16 与 rank1 的 8 不符 ->
        # rank1 卡在 G2，rank0 在 G1 等 rank1，整条链卡住；G3 为独立单成员组，照常完成。
        "groups": [
            {"group_id": "G1", "ranks": [0, 1]},
            {"group_id": "G2", "ranks": [1, 2]},
            {"group_id": "G3", "ranks": [3]},
        ],
        "ranks": [
            {"rank": 0, "calls": [
                {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
            ]},
            {"rank": 1, "calls": [
                {"group_id": "G2", "op": "all_reduce", "dtype": "float32", "numel": 8},
                {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
            ]},
            {"rank": 2, "calls": [
                {"group_id": "G2", "op": "all_reduce", "dtype": "float32", "numel": 16},
            ]},
            {"rank": 3, "calls": [
                {"group_id": "G3", "op": "all_reduce", "dtype": "float16", "numel": 128},
            ]},
        ],
        "modifications": [
            # 改法 1：把 rank2 的 G2 numel 改成 8，参数一致 -> G2 先会合，
            # rank1 推进后 G1 也会合，整条跨组等待链解开（重算 G1+G2，复用 G3）。
            {"rank": 2, "call_index": 0, "numel": 8},
            # 改法 2：独立组 G3 上的改动，只重算 G3，G1/G2 复用原清单结果。
            {"rank": 3, "call_index": 0, "numel": 256},
        ],
    },
}


class BatchPrecheckRequest(PrecheckRequest):
    """批量预检：原清单 + 1~8 种彼此独立的 numel 改法（各自从原清单起算）。"""

    model_config = ConfigDict(
        json_schema_extra={"examples": [BATCH_CHAIN_FIX]}
    )

    modifications: list[NumelModification] = Field(
        min_length=1,
        max_length=8,
        description="1~8 种改法；每种指定 rank、从 0 开始的调用下标和新 numel，单独从原清单起算",
    )


# ---------------------------------------------------------------- 响应模型

class CompletedCall(BaseModel):
    """一次成功会合的调用。"""

    round: int = Field(description="第几轮完成的（同一轮内互不依赖）")
    group_id: str
    group_call_index: int = Field(description="组内第几次调用（按各成员对该组的调用次序配对，从 0 计）")
    op: str
    dtype: str
    numel: int
    src: Optional[int]
    ranks: list[int]
    positions: dict[str, int] = Field(description="各成员该次调用在各自清单中的位置（key 为 rank 的字符串形式）")


class ParamMismatchIssue(BaseModel):
    """参数不符：全员到齐但 op/dtype/numel/src 不一致。"""

    group_id: str
    group_call_index: int
    ranks: list[int]
    positions: dict[str, int]
    mismatched_fields: dict[str, dict[str, Any]] = Field(
        description="不一致的字段 -> {rank: 该 rank 提交的取值}"
    )


class ArrivedRank(BaseModel):
    rank: int
    position: int


class MissingRank(BaseModel):
    rank: int
    submitted_calls_to_group: int = Field(description="该 rank 对此组实际提交的调用次数")


class MissingMemberIssue(BaseModel):
    """成员漏调：有成员到齐等待，但某成员提交的清单里根本没有这次调用。"""

    group_id: str
    group_call_index: int
    arrived: list[ArrivedRank]
    missing_ranks: list[MissingRank]


class CycleStep(BaseModel):
    """等待环上的一步：rank 卡在某次调用上，等待下一个 rank。"""

    rank: int
    group_id: str
    position: int = Field(description="该调用在此 rank 清单中的位置")
    group_call_index: int
    op: str
    waits_for: int


class DeadlockCycle(BaseModel):
    """跨组互等：完整的等待环。"""

    ranks_in_cycle: list[int]
    cycle: list[CycleStep]


class StuckRank(BaseModel):
    """一个被卡住的 rank 及其当前调用。"""

    rank: int
    position: int
    group_id: str
    group_call_index: int
    reason: Literal["param_mismatch", "deadlock_cycle", "waiting_for_member", "missing_member_call"]
    waits_for: list[int] = Field(description="正在等待的 rank（对方被卡在更早的调用上）")
    missing_calls: list[int] = Field(description="清单中根本没有本次调用的成员 rank")


class Issues(BaseModel):
    param_mismatch: list[ParamMismatchIssue]
    missing_member_calls: list[MissingMemberIssue]
    deadlock_cycles: list[DeadlockCycle]


class PrecheckResponse(BaseModel):
    ok: bool = Field(description="全部调用都能完成时为 true")
    summary: dict[str, int]
    completed_calls: list[CompletedCall]
    issues: Issues
    stuck_ranks: list[StuckRank]


# ---------------------------------------------------------------- 批量响应模型


class AppliedModification(NumelModification):
    """实际应用的改法（回显），并补充被改调用所属组等定位信息。"""

    group_id: str = Field(description="被改调用所属的进程组")
    group_call_index: int = Field(description="被改调用是该 rank 对此组的第几次调用（从 0 计）")


class VariantReport(BaseModel):
    """一种改法的预检结果：改法本身、实际重算的组、完整预检报告。"""

    modification: AppliedModification
    rerun_groups: list[str] = Field(
        description="本次实际重跑的组：被改调用所在组及通过共享 rank 直接或间接相连的组；"
                    "其余组复用原清单结果"
    )
    report: PrecheckResponse


class BaselineReport(BaseModel):
    """原清单的预检结果（全量模拟，rerun_groups 即全部组）。"""

    rerun_groups: list[str]
    report: PrecheckResponse


class BatchPrecheckResponse(BaseModel):
    """批量预检响应：原清单报告 + 每种改法各自的报告（顺序与请求一致）。"""

    baseline: BaselineReport
    variants: list[VariantReport]
