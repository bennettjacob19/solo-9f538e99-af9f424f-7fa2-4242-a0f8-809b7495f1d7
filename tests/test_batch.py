"""/precheck/batch 批量预检测试。

核心不变量：
1. 批量里每个改法的 report，与把改后清单单独 POST /precheck 的结果完全一致
   （轮次、卡点、调用位置、summary 全部相等）。
2. rerun_groups 恰好是被改调用所在连通分量（共享 rank 直接/间接相连的组）。
3. 改 numel 能解开参数不符引发的跨组等待链；独立组的改动只重算自己。
"""
from __future__ import annotations

import copy

from fastapi.testclient import TestClient

from app.main import app
from app.models import BATCH_CHAIN_FIX, CROSS_GROUP_DEADLOCK

client = TestClient(app)


def post_single(payload: dict):
    return client.post("/precheck", json=payload)


def post_batch(payload: dict):
    return client.post("/precheck/batch", json=payload)


def apply_mod(payload: dict, mod: dict) -> dict:
    """在原清单 dict 上应用一处改法，得到可单独提交的完整清单。"""
    out = copy.deepcopy(payload)
    for rt in out["ranks"]:
        if rt["rank"] == mod["rank"]:
            rt["calls"][mod["call_index"]]["numel"] = mod["numel"]
            return out
    raise KeyError(mod["rank"])


def assert_report_equal(actual: dict, expected: dict) -> None:
    assert actual == expected  # 逐字段相等：轮次/卡点/位置/summary 全锁死


# ------------------------------------------------------------- 等价性

def test_baseline_report_equals_single_precheck():
    payload = copy.deepcopy(BATCH_CHAIN_FIX["value"])
    body = post_batch(payload).json()
    single = post_single(payload).json()
    assert body["baseline"]["rerun_groups"] == ["G1", "G2", "G3"]
    assert_report_equal(body["baseline"]["report"], single)


def test_every_variant_equals_independent_single_submission():
    payload = copy.deepcopy(BATCH_CHAIN_FIX["value"])
    body = post_batch(payload).json()
    assert len(body["variants"]) == 2
    for variant in body["variants"]:
        single = post_single(apply_mod(payload, variant["modification"])).json()
        assert_report_equal(variant["report"], single)


def test_batch_equivalence_on_deadlock_and_missing_member_payloads():
    """死锁/漏调等非参数不符场景，批量结果同样与逐份提交一致。"""
    base = copy.deepcopy(CROSS_GROUP_DEADLOCK)
    base["modifications"] = [
        {"rank": 0, "call_index": 1, "numel": 512},   # 死锁分量内改动，仍死锁
        {"rank": 3, "call_index": 0, "numel": 64},    # 独立组 G4 改动
        {"rank": 4, "call_index": 0, "numel": 64},    # 同属 G4 分量
    ]
    body = post_batch(base).json()
    for variant in body["variants"]:
        single = post_single(apply_mod(base, variant["modification"])).json()
        assert_report_equal(variant["report"], single)


def test_batch_equivalence_when_modification_changes_nothing():
    """新 numel 与原值相同：照常出报告，且与逐份提交一致。"""
    payload = copy.deepcopy(BATCH_CHAIN_FIX["value"])
    payload["modifications"] = [{"rank": 0, "call_index": 0, "numel": 8}]
    body = post_batch(payload).json()
    variant = body["variants"][0]
    assert variant["rerun_groups"] == ["G1", "G2"]
    assert_report_equal(
        variant["report"], post_single(apply_mod(payload, payload["modifications"][0])).json()
    )
    # 与原清单报告一致（改了个相同的值）
    assert_report_equal(variant["report"], body["baseline"]["report"])


# ------------------------------------------------------------- 重算范围

def test_rerun_groups_are_exactly_the_connected_component():
    payload = {
        # G1-G2-G3 经共享 rank 连成一条链；G4 独立
        "groups": [
            {"group_id": "G1", "ranks": [0, 1]},
            {"group_id": "G2", "ranks": [1, 2]},
            {"group_id": "G3", "ranks": [2, 3]},
            {"group_id": "G4", "ranks": [4, 5]},
        ],
        "ranks": [
            {"rank": 0, "calls": [
                {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8}]},
            {"rank": 1, "calls": [
                {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
                {"group_id": "G2", "op": "all_reduce", "dtype": "float32", "numel": 8}]},
            {"rank": 2, "calls": [
                {"group_id": "G2", "op": "all_reduce", "dtype": "float32", "numel": 8},
                {"group_id": "G3", "op": "all_reduce", "dtype": "float32", "numel": 8}]},
            {"rank": 3, "calls": [
                {"group_id": "G3", "op": "all_reduce", "dtype": "float32", "numel": 8}]},
            {"rank": 4, "calls": [
                {"group_id": "G4", "op": "all_reduce", "dtype": "float32", "numel": 8}]},
            {"rank": 5, "calls": [
                {"group_id": "G4", "op": "all_reduce", "dtype": "float32", "numel": 8}]},
        ],
        "modifications": [
            {"rank": 0, "call_index": 0, "numel": 16},   # 链分量：G1/G2/G3 全重算
            {"rank": 4, "call_index": 0, "numel": 16},   # 独立分量：只重算 G4
        ],
    }
    body = post_batch(payload).json()
    assert body["variants"][0]["rerun_groups"] == ["G1", "G2", "G3"]
    assert body["variants"][1]["rerun_groups"] == ["G4"]
    # 两种改法仍与逐份提交等价
    for variant in body["variants"]:
        single = post_single(apply_mod(payload, variant["modification"])).json()
        assert_report_equal(variant["report"], single)


def test_independent_component_entries_are_reused_verbatim():
    """独立组改动：被重算组的条目变化，复用组的完成条目与原清单逐字段相同。"""
    payload = copy.deepcopy(BATCH_CHAIN_FIX["value"])
    body = post_batch(payload).json()
    baseline_done = body["baseline"]["report"]["completed_calls"]
    # 改法 2 只动 G3
    g3_variant = body["variants"][1]
    assert g3_variant["rerun_groups"] == ["G3"]
    g12_entries = [c for c in g3_variant["report"]["completed_calls"] if c["group_id"] != "G3"]
    baseline_g12 = [c for c in baseline_done if c["group_id"] != "G3"]
    assert g12_entries == baseline_g12  # G1/G2 结果原样复用（含 round/positions）
    # G3 条目反映新 numel（单成员组改后仍可完成）
    g3_entries = [c for c in g3_variant["report"]["completed_calls"] if c["group_id"] == "G3"]
    assert len(g3_entries) == 1
    assert g3_entries[0]["numel"] == 256
    assert g3_entries[0]["positions"] == {"3": 0}


# ------------------------------------------------------------- 业务效果

def test_numel_fix_unblocks_cross_group_waiting_chain():
    """改对 numel 后，参数不符消失，跨组等待链整条打通，全部完成。"""
    payload = copy.deepcopy(BATCH_CHAIN_FIX["value"])
    body = post_batch(payload).json()
    # 原清单：G2 参数不符 -> 链上三个 rank 全卡，G3 完成
    baseline = body["baseline"]["report"]
    assert baseline["ok"] is False
    assert [c["group_id"] for c in baseline["completed_calls"]] == ["G3"]
    assert len(baseline["issues"]["param_mismatch"]) == 1
    assert {s["rank"] for s in baseline["stuck_ranks"]} == {0, 1, 2}

    # 改法 1：rank2 的 G2 numel 16 -> 8，重算 G1+G2，复用 G3
    fix = body["variants"][0]
    assert fix["modification"] == {
        "rank": 2, "call_index": 0, "numel": 8,
        "group_id": "G2", "group_call_index": 0,
    }
    assert fix["rerun_groups"] == ["G1", "G2"]
    report = fix["report"]
    assert report["ok"] is True
    assert report["stuck_ranks"] == []
    assert report["issues"] == {
        "param_mismatch": [], "missing_member_calls": [], "deadlock_cycles": [],
    }
    # 轮次与逐份提交一致：G2/G3 同轮先完成，rank1 推进后 G1 第二轮完成
    rounds = {(c["group_id"], c["round"]) for c in report["completed_calls"]}
    assert rounds == {("G2", 0), ("G3", 0), ("G1", 1)}
    assert report["summary"] == {
        "groups": 3, "ranks": 4, "submitted_calls": 5,
        "completed_calls": 5, "stuck_calls": 0,
        "param_mismatch": 0, "missing_member_calls": 0, "deadlock_cycles": 0,
    }


def test_variants_are_independent_each_starting_from_original():
    """两种改法互不影响：都从原清单起算，改法 2 的 G1/G2 保持原卡点。"""
    payload = copy.deepcopy(BATCH_CHAIN_FIX["value"])
    body = post_batch(payload).json()
    g3_only = body["variants"][1]["report"]
    assert g3_only["ok"] is False  # G1/G2 链仍是原清单的卡点
    assert {s["rank"] for s in g3_only["stuck_ranks"]} == {0, 1, 2}


# ------------------------------------------------------------- 入参校验

def test_batch_requires_at_least_one_modification():
    payload = copy.deepcopy(BATCH_CHAIN_FIX["value"])
    payload["modifications"] = []
    assert post_batch(payload).status_code == 422


def test_batch_rejects_more_than_eight_modifications():
    payload = copy.deepcopy(BATCH_CHAIN_FIX["value"])
    payload["modifications"] = [
        {"rank": 3, "call_index": 0, "numel": 64 + i} for i in range(9)
    ]
    assert post_batch(payload).status_code == 422


def test_batch_rejects_unknown_rank_and_call_index_out_of_range():
    payload = copy.deepcopy(BATCH_CHAIN_FIX["value"])
    payload["modifications"] = [{"rank": 9, "call_index": 0, "numel": 8}]
    resp = post_batch(payload)
    assert resp.status_code == 400
    assert "不存在的 rank" in resp.json()["detail"]

    payload["modifications"] = [{"rank": 0, "call_index": 5, "numel": 8}]
    resp = post_batch(payload)
    assert resp.status_code == 400
    assert "越界" in resp.json()["detail"]


def test_batch_rejects_duplicate_modifications():
    payload = copy.deepcopy(BATCH_CHAIN_FIX["value"])
    payload["modifications"] = [
        {"rank": 2, "call_index": 0, "numel": 8},
        {"rank": 2, "call_index": 0, "numel": 8},
    ]
    resp = post_batch(payload)
    assert resp.status_code == 400
    assert "改法重复" in resp.json()["detail"]


def test_batch_inherits_base_request_validation():
    payload = copy.deepcopy(BATCH_CHAIN_FIX["value"])
    payload["groups"].append({"group_id": "G1", "ranks": [9]})  # 组 ID 重复
    assert post_batch(payload).status_code == 400


def test_batch_accepts_exactly_eight_modifications():
    payload = copy.deepcopy(BATCH_CHAIN_FIX["value"])
    payload["modifications"] = [
        {"rank": 3, "call_index": 0, "numel": 64 + i} for i in range(8)
    ]
    # 同位置不同 numel 是 8 种不同改法，全部受理；去重后等价性仍成立
    resp = post_batch(payload)
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["variants"]) == 8
    for variant in body["variants"]:
        single = post_single(apply_mod(payload, variant["modification"])).json()
        assert_report_equal(variant["report"], single)
