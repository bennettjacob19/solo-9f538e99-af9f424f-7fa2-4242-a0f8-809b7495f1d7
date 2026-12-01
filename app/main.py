"""FastAPI 入口：POST /precheck 做开跑前预检，/docs 里可直接试跑样例。"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException

from .checker import run_batch_precheck, run_precheck
from .models import BatchPrecheckRequest, BatchPrecheckResponse, PrecheckRequest, PrecheckResponse

app = FastAPI(
    title="多卡训练集合通信预检",
    description=(
        "开跑前提交各进程组成员、各 rank 按执行顺序排列的阻塞调用清单，"
        "模拟同组按调用次序配对（成员到齐且 op/dtype/numel 一致、broadcast 的 src 一致才完成，"
        "每个 rank 完成当前调用才能继续），找出会卡住的调用："
        "参数不符、成员漏调、跨组互等（给出完整等待环）。"
        "仅覆盖 SUM 的 all_reduce 与 broadcast。"
        "/precheck/batch 可一次提交原清单和 1~8 种 numel 改法，只重算受影响的连通分量。"
    ),
    version="1.1.0",
)


@app.get("/healthz", summary="健康检查")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/precheck", response_model=PrecheckResponse, summary="预检阻塞调用")
def precheck(req: PrecheckRequest) -> dict:
    _validate(req)
    return run_precheck(req)


@app.post(
    "/precheck/batch",
    response_model=BatchPrecheckResponse,
    summary="批量预检：原清单 + 1~8 种 numel 改法（增量重算）",
)
def precheck_batch(req: BatchPrecheckRequest) -> dict:
    _validate(req)
    _validate_modifications(req)
    return run_batch_precheck(req)


def _validate(req: PrecheckRequest) -> None:
    """业务规则校验（模式校验之外的部分）。"""
    ids = [g.group_id for g in req.groups]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise HTTPException(400, f"group_id 重复: {dup}")
    members = {g.group_id: set(g.ranks) for g in req.groups}
    seen: set[int] = set()
    for rt in req.ranks:
        if rt.rank in seen:
            raise HTTPException(400, f"rank {rt.rank} 的调用清单重复提交")
        seen.add(rt.rank)
        for i, c in enumerate(rt.calls):
            if c.group_id not in members:
                raise HTTPException(
                    400, f"rank {rt.rank} 第 {i} 个调用引用了未定义的组 '{c.group_id}'"
                )
            if rt.rank not in members[c.group_id]:
                raise HTTPException(
                    400, f"rank {rt.rank} 不是组 '{c.group_id}' 的成员，不能发起该组调用"
                )
            if c.op == "broadcast" and c.src not in members[c.group_id]:
                raise HTTPException(
                    400,
                    f"rank {rt.rank} 第 {i} 个调用的 src={c.src} 不在组 '{c.group_id}' 内",
                )


def _validate_modifications(req: BatchPrecheckRequest) -> None:
    """改法定位校验：rank 须存在、下标须落在清单内、改法不得完全重复。"""
    trace_len = {rt.rank: len(rt.calls) for rt in req.ranks}
    known_ranks = set(trace_len) | {r for g in req.groups for r in g.ranks}
    seen: set[tuple[int, int, int]] = set()
    for m in req.modifications:
        if m.rank not in known_ranks:
            raise HTTPException(400, f"改法引用了不存在的 rank {m.rank}")
        length = trace_len.get(m.rank, 0)
        if m.call_index >= length:
            raise HTTPException(
                400,
                f"rank {m.rank} 的清单只有 {length} 个调用，"
                f"call_index={m.call_index} 越界（从 0 开始）",
            )
        key = (m.rank, m.call_index, m.numel)
        if key in seen:
            raise HTTPException(
                400,
                f"改法重复: rank={m.rank}, call_index={m.call_index}, numel={m.numel}",
            )
        seen.add(key)
