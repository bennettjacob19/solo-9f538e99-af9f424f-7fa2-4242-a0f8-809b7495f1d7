"""核心预检逻辑。

语义：
- 同组按调用次序配对：各成员对某组的第 k 次调用配成同一个会合（rendezvous）。
- 会合完成条件：组成员全部到齐，且 op/dtype/numel 一致；broadcast 的 src 也须一致。
- 阻塞语义：每个 rank 当前调用完成后才能推进到下一个调用。
- 某组卡住不影响其余组：每轮把所有“可完成”的会合全部完成，直到没有进展。
- 卡住分类：参数不符（全员到齐但参数不一致）、成员漏调（某成员清单里根本没有
  这次调用）、跨组互等（等待图上存在环，给出完整等待环）。

批量预检（run_batch_precheck）：
- 把“共享 rank 的组”视为同一个连通分量；一次 numel 改动只可能影响被改调用所在
  分量（被改组 + 通过共享 rank 直接或间接相连的组）。
- 受影响分量用改后的清单单独模拟，其余分量直接复用原清单报告，再合并成一份与
  逐份提交 /precheck 完全一致的报告（轮次、卡点、调用位置均相同）。
"""
from __future__ import annotations

from collections import defaultdict
from typing import Optional

from .models import Call, NumelModification, PrecheckRequest


# ================================================================ 数据准备


def _build_universe(req: PrecheckRequest) -> dict:
    """把请求整理成模拟所需的全部索引结构。"""
    groups: dict[str, list[int]] = {g.group_id: list(g.ranks) for g in req.groups}
    traces: dict[int, list[Call]] = {rt.rank: list(rt.calls) for rt in req.ranks}
    all_ranks = sorted(set(traces) | {r for members in groups.values() for r in members})
    for r in all_ranks:
        traces.setdefault(r, [])  # 组成员未提交清单 => 视为空调用序列

    # ordinal[r][i]：rank r 第 i 个调用是它对所属组的第几次调用（从 0 计）
    ordinal: dict[int, list[int]] = {}
    total_to_group: dict[tuple[int, str], int] = {}
    for r, calls in traces.items():
        counter: dict[str, int] = defaultdict(int)
        ordinal[r] = []
        for c in calls:
            ordinal[r].append(counter[c.group_id])
            counter[c.group_id] += 1
        for g, n in counter.items():
            total_to_group[(r, g)] = n
    return {
        "groups": groups,
        "traces": traces,
        "all_ranks": all_ranks,
        "ordinal": ordinal,
        "total_to_group": total_to_group,
    }


# ================================================================ 单份模拟


def run_precheck(req: PrecheckRequest) -> dict:
    return _simulate(_build_universe(req))


def _simulate(universe: dict, scope_ranks: Optional[set[int]] = None) -> dict:
    """模拟执行并出报告。

    scope_ranks 给定时只模拟这些 rank（恰好构成一个连通分量）：他们的调用只会
    落在分量内的组上，组的全体成员也都在 scope 内，因此分量内演化与全局运行
    完全一致，完成轮次/卡点位置不变。
    """
    groups: dict[str, list[int]] = universe["groups"]
    traces: dict[int, list[Call]] = universe["traces"]
    all_ranks: list[int] = universe["all_ranks"]
    ordinal: dict[int, list[int]] = universe["ordinal"]
    total_to_group: dict[tuple[int, str], int] = universe["total_to_group"]
    scope = set(all_ranks) if scope_ranks is None else set(scope_ranks)

    pc = {r: 0 for r in scope}  # 每个 rank 当前待完成的调用下标

    def head(r: int) -> tuple[str, int] | None:
        if pc[r] >= len(traces[r]):
            return None
        return traces[r][pc[r]].group_id, ordinal[r][pc[r]]

    def signature(call: Call) -> tuple:
        # 参与一致性核对的字段；all_reduce 的 src 恒为 None
        return (call.op, call.dtype, call.numel, call.src if call.op == "broadcast" else None)

    # ---------- 1. 模拟执行：反复完成所有“成员到齐且参数一致”的会合 ----------
    completed: list[dict] = []
    round_no = 0
    while True:
        heads: dict[tuple[str, int], dict[int, Call]] = defaultdict(dict)
        for r in sorted(scope):
            h = head(r)
            if h is not None:
                heads[h][r] = traces[r][pc[r]]
        ready = []
        for (g, k), arrived in heads.items():
            if set(arrived) != set(groups[g]):
                continue  # 成员未到齐
            if len({signature(c) for c in arrived.values()}) != 1:
                continue  # 参数不一致，卡住
            ready.append((g, k, arrived))
        if not ready:
            break
        # 不同会合的 rank 集合互不相交（每个 rank 只有一个当前调用），可同轮完成
        for g, k, arrived in sorted(ready, key=lambda t: (t[0], t[1])):
            sample = next(iter(arrived.values()))
            completed.append({
                "round": round_no,
                "group_id": g,
                "group_call_index": k,
                "op": sample.op,
                "dtype": sample.dtype,
                "numel": sample.numel,
                "src": sample.src if sample.op == "broadcast" else None,
                "ranks": sorted(arrived),
                "positions": {str(r): pc[r] for r in sorted(arrived)},
            })
            for r in arrived:
                pc[r] += 1
        round_no += 1

    # ---------- 2. 卡住分析：参数不符 / 成员漏调，并构建等待图 ----------
    stuck_heads: dict[tuple[str, int], list[int]] = defaultdict(list)
    for r in sorted(scope):
        h = head(r)
        if h is not None:
            stuck_heads[h].append(r)

    param_mismatch: list[dict] = []
    missing_member_calls: list[dict] = []
    wait_edges: dict[int, set[int]] = defaultdict(set)  # rank -> 它在等的 rank
    stuck_info: dict[int, dict] = {}

    for (g, k), arrived in sorted(stuck_heads.items()):
        members = groups[g]
        positions = {str(r): pc[r] for r in sorted(arrived)}
        if set(arrived) == set(members):
            # 全员到齐仍无法完成 => 参数不符
            values: dict[str, dict[str, object]] = defaultdict(dict)
            for r in arrived:
                c = traces[r][pc[r]]
                values["op"][str(r)] = c.op
                values["dtype"][str(r)] = c.dtype
                values["numel"][str(r)] = c.numel
                values["src"][str(r)] = c.src if c.op == "broadcast" else None
            mismatched = {f: v for f, v in values.items() if len(set(v.values())) > 1}
            param_mismatch.append({
                "group_id": g,
                "group_call_index": k,
                "ranks": sorted(arrived),
                "positions": positions,
                "mismatched_fields": mismatched,
            })
            for r in arrived:
                stuck_info[r] = {
                    "reason": "param_mismatch",
                    "group_id": g,
                    "group_call_index": k,
                    "waits_for": [],
                    "missing_calls": [],
                }
        else:
            missing = [m for m in members if m not in arrived]
            # 清单里根本没有第 k 次对该组的调用 => 漏调（永远等不到）
            never = sorted(m for m in missing if total_to_group.get((m, g), 0) <= k)
            # 后面还有该组的调用，但被卡在更早的调用上 => 等待边
            blocked = sorted(m for m in missing if total_to_group.get((m, g), 0) > k)
            if never:
                missing_member_calls.append({
                    "group_id": g,
                    "group_call_index": k,
                    "arrived": [{"rank": r, "position": pc[r]} for r in sorted(arrived)],
                    "missing_ranks": [
                        {"rank": m, "submitted_calls_to_group": total_to_group.get((m, g), 0)}
                        for m in never
                    ],
                })
            for r in arrived:
                wait_edges[r].update(blocked)
                stuck_info[r] = {
                    "reason": "waiting_for_member" if blocked else "missing_member_call",
                    "group_id": g,
                    "group_call_index": k,
                    "waits_for": blocked,
                    "missing_calls": never,
                }

    # ---------- 3. 跨组互等：在等待图上找环，给出完整等待环 ----------
    raw_cycles = _find_cycles(wait_edges)
    cycles: list[dict] = []
    in_cycle: set[int] = set()
    for scc, path in raw_cycles:
        in_cycle.update(scc)
        steps = []
        for a, b in zip(path, path[1:]):
            c = traces[a][pc[a]]
            steps.append({
                "rank": a,
                "group_id": c.group_id,
                "position": pc[a],
                "group_call_index": ordinal[a][pc[a]],
                "op": c.op,
                "waits_for": b,
            })
        cycles.append({"ranks_in_cycle": scc, "cycle": steps})
    for r in in_cycle:
        if r in stuck_info and stuck_info[r]["reason"] == "waiting_for_member":
            stuck_info[r]["reason"] = "deadlock_cycle"

    stuck_ranks = [
        {"rank": r, "position": pc[r], **stuck_info[r]}
        for r in sorted(stuck_info)
    ]

    total_calls = sum(len(traces[r]) for r in scope)
    done_calls = sum(pc.values())
    return {
        "ok": not stuck_ranks,
        "summary": {
            "groups": len(groups),
            "ranks": len(all_ranks),
            "submitted_calls": total_calls,
            "completed_calls": done_calls,
            "stuck_calls": total_calls - done_calls,
            "param_mismatch": len(param_mismatch),
            "missing_member_calls": len(missing_member_calls),
            "deadlock_cycles": len(cycles),
        },
        "completed_calls": completed,
        "issues": {
            "param_mismatch": param_mismatch,
            "missing_member_calls": missing_member_calls,
            "deadlock_cycles": cycles,
        },
        "stuck_ranks": stuck_ranks,
    }


# ================================================================ 连通分量


def _connected_components(universe: dict) -> tuple[dict[str, int], list[list[str]], list[list[int]]]:
    """组为节点、共享 rank 即连边，求连通分量。

    返回 (组 -> 分量 id, 每个分量的组列表, 每个分量的 rank 列表)。
    """
    groups: dict[str, list[int]] = universe["groups"]
    groups_of_rank: dict[int, list[str]] = defaultdict(list)
    for g, members in groups.items():
        for r in members:
            groups_of_rank[r].append(g)

    adj: dict[str, set[str]] = defaultdict(set)
    for gs in groups_of_rank.values():
        for g in gs:
            adj[g].update(gs)

    comp_of_group: dict[str, int] = {}
    comp_groups: list[list[str]] = []
    comp_ranks: list[list[int]] = []
    for start in groups:  # dict 按请求内组顺序遍历，分量编号稳定
        if start in comp_of_group:
            continue
        cid = len(comp_groups)
        seen_groups: set[str] = set()
        stack = [start]
        while stack:
            g = stack.pop()
            if g in seen_groups:
                continue
            seen_groups.add(g)
            comp_of_group[g] = cid
            stack.extend(adj[g] - seen_groups)
        ranks = set()
        for g in seen_groups:
            ranks.update(groups[g])
        comp_groups.append(sorted(seen_groups))
        comp_ranks.append(sorted(ranks))
    return comp_of_group, comp_groups, comp_ranks


# ================================================================ 批量预检


def run_batch_precheck(req: PrecheckRequest) -> dict:
    """原清单 + 多种 numel 改法的批量预检。

    每个改法独立从原清单起算：只重算受影响连通分量，其余分量复用原清单结果，
    合并出的报告与把改后清单逐份提交 /precheck 完全一致。
    """
    universe = _build_universe(req)
    baseline = _simulate(universe)
    comp_of_group, comp_groups, comp_ranks = _connected_components(universe)

    variants: list[dict] = []
    for mod in req.modifications:  # type: ignore[attr-defined]
        target_group = universe["traces"][mod.rank][mod.call_index].group_id
        cid = comp_of_group[target_group]
        rerun_groups = comp_groups[cid]
        scope = set(comp_ranks[cid])

        modified = req.model_copy(deep=True)
        for rt in modified.ranks:
            if rt.rank == mod.rank:
                rt.calls[mod.call_index].numel = mod.numel
                break
        mod_universe = _build_universe(modified)
        scoped = _simulate(mod_universe, scope_ranks=scope)
        report = _merge_reports(baseline, scoped, rerun_groups, universe)

        variants.append({
            "modification": {
                "rank": mod.rank,
                "call_index": mod.call_index,
                "numel": mod.numel,
                "group_id": target_group,
                "group_call_index": universe["ordinal"][mod.rank][mod.call_index],
            },
            "rerun_groups": rerun_groups,
            "report": report,
        })

    return {
        "baseline": {
            "rerun_groups": sorted(universe["groups"]),
            "report": baseline,
        },
        "variants": variants,
    }


def _merge_reports(
    baseline: dict, scoped: dict, rerun_groups: list[str], universe: dict
) -> dict:
    """把分量重算结果与原清单其余分量的结果合并成一份完整报告。"""
    rerun = set(rerun_groups)
    scope_ranks = set()
    for g in rerun:
        scope_ranks.update(universe["groups"][g])

    # 会合：丢掉原报告里分量内的旧条目，换上重算条目；轮次在分量内局部模拟
    # 与全局模拟一致，按 (轮次, 组, 组内次序) 排序后与逐份提交顺序相同。
    completed = [c for c in baseline["completed_calls"] if c["group_id"] not in rerun]
    completed.extend(scoped["completed_calls"])
    completed.sort(key=lambda c: (c["round"], c["group_id"], c["group_call_index"]))

    issues: dict[str, list] = {}
    for key in ("param_mismatch", "missing_member_calls"):
        items = [x for x in baseline["issues"][key] if x["group_id"] not in rerun]
        items.extend(scoped["issues"][key])
        items.sort(key=lambda x: (x["group_id"], x["group_call_index"]))
        issues[key] = items
    # 等待环必落在单个连通分量内（等待边只连同组成员），按环上 rank 判定归属
    cycles = [
        x for x in baseline["issues"]["deadlock_cycles"]
        if not set(x["ranks_in_cycle"]) & scope_ranks
    ]
    cycles.extend(scoped["issues"]["deadlock_cycles"])
    cycles.sort(key=lambda x: x["ranks_in_cycle"])
    issues["deadlock_cycles"] = cycles

    stuck_ranks = [s for s in baseline["stuck_ranks"] if s["rank"] not in scope_ranks]
    stuck_ranks.extend(scoped["stuck_ranks"])
    stuck_ranks.sort(key=lambda s: s["rank"])

    total_calls = sum(len(c) for c in universe["traces"].values())
    done_calls = sum(len(c["ranks"]) for c in completed)
    return {
        "ok": not stuck_ranks,
        "summary": {
            "groups": len(universe["groups"]),
            "ranks": len(universe["all_ranks"]),
            "submitted_calls": total_calls,
            "completed_calls": done_calls,
            "stuck_calls": total_calls - done_calls,
            "param_mismatch": len(issues["param_mismatch"]),
            "missing_member_calls": len(issues["missing_member_calls"]),
            "deadlock_cycles": len(issues["deadlock_cycles"]),
        },
        "completed_calls": completed,
        "issues": issues,
        "stuck_ranks": stuck_ranks,
    }


# ================================================================ 等待环检测


def _find_cycles(adj: dict[int, set[int]]) -> list[tuple[list[int], list[int]]]:
    """在等待图上找强连通分量，返回 [(分量成员, 一条完整等待环路径[首尾相同])]。"""
    nodes = set(adj) | {v for vs in adj.values() for v in vs}
    index_of: dict[int, int] = {}
    low: dict[int, int] = {}
    on_stack: set[int] = set()
    stack: list[int] = []
    sccs: list[list[int]] = []
    counter = 0

    def strongconnect(v: int) -> None:
        nonlocal counter
        index_of[v] = low[v] = counter
        counter += 1
        stack.append(v)
        on_stack.add(v)
        for w in adj.get(v, ()):
            if w not in index_of:
                strongconnect(w)
                low[v] = min(low[v], low[w])
            elif w in on_stack:
                low[v] = min(low[v], index_of[w])
        if low[v] == index_of[v]:
            scc = []
            while True:
                w = stack.pop()
                on_stack.discard(w)
                scc.append(w)
                if w == v:
                    break
            if len(scc) > 1:  # 等待边不会自指，分量大于 1 即存在环
                sccs.append(sorted(scc))

    for v in sorted(nodes):
        if v not in index_of:
            strongconnect(v)

    return [(scc, _extract_cycle(set(scc), adj)) for scc in sccs]


def _extract_cycle(scc: set[int], adj: dict[int, set[int]]) -> list[int]:
    """在强连通分量内从最小 rank 出发找一条回到起点的环路径。"""
    start = min(scc)
    path = [start]
    on_path = {start}

    def dfs(u: int) -> bool:
        for v in sorted(adj.get(u, ())):
            if v not in scc:
                continue
            if v == start:
                return True
            if v not in on_path:
                on_path.add(v)
                path.append(v)
                if dfs(v):
                    return True
                path.pop()
                on_path.discard(v)
        return False

    dfs(start)  # 强连通分量保证存在经过起点的环
    return path + [start]
