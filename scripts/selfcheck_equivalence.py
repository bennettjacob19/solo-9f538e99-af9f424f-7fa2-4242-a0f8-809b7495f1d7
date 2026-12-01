"""随机化等价性自检（不放 tests/，避免引入随机依赖）。

对每个随机清单：
1. 随机挑 1~8 个 (rank, call_index, numel) 改法打 /precheck/batch；
2. 每个改法改出完整清单后单独打 /precheck；
3. 逐字段对比批量报告与单独报告，必须完全相等；
4. 同时核对 rerun_groups 与连通分量真值一致。
"""
from __future__ import annotations

import random
import sys

from fastapi.testclient import TestClient

from app.checker import _build_universe, _connected_components
from app.main import app

client = TestClient(app)


def random_payload(rng: random.Random) -> dict:
    n_groups = rng.randint(1, 5)
    n_ranks = rng.randint(1, 7)
    groups = []
    for g in range(n_groups):
        size = rng.randint(1, min(3, n_ranks))
        members = rng.sample(range(n_ranks), size)
        groups.append({"group_id": f"G{g}", "ranks": members})
    member_of = {g["group_id"]: set(g["ranks"]) for g in groups}
    ranks = []
    for r in range(n_ranks):
        own_groups = [g["group_id"] for g in groups if r in member_of[g["group_id"]]]
        if not own_groups:
            ranks.append({"rank": r, "calls": []})
            continue
        calls = []
        for _ in range(rng.randint(0, 5)):
            gid = rng.choice(own_groups)
            op = rng.choice(["all_reduce", "broadcast"])
            call = {
                "group_id": gid,
                "op": op,
                "dtype": rng.choice(["float32", "float16", "int64"]),
                "numel": rng.choice([8, 16, 32]),
            }
            if op == "broadcast":
                call["src"] = rng.choice(sorted(member_of[gid]))
            calls.append(call)
        ranks.append({"rank": r, "calls": calls})
    return {"groups": groups, "ranks": ranks}


def main() -> int:
    rng = random.Random(20261201)
    trials = 400
    for t in range(trials):
        payload = random_payload(rng)
        # 连通分量真值
        from app.models import PrecheckRequest
        universe = _build_universe(PrecheckRequest.model_validate(payload))
        comp_of, comp_groups, _ = _connected_components(universe)
        comp_truth = {}
        for g, cid in comp_of.items():
            comp_truth.setdefault(cid, set()).update(comp_groups[cid])

        # 收集所有可改位置
        spots = [
            (rt["rank"], i)
            for rt in payload["ranks"]
            for i in range(len(rt["calls"]))
        ]
        if not spots:
            continue
        n_mods = rng.randint(1, min(8, len(spots)))
        mods = []
        seen = set()
        for rank, idx in rng.sample(spots, n_mods):
            numel = rng.choice([8, 16, 32, 64])
            key = (rank, idx, numel)
            if key in seen:
                continue
            seen.add(key)
            mods.append({"rank": rank, "call_index": idx, "numel": numel})
        if not mods:
            continue
        batch_payload = {**payload, "modifications": mods}
        resp = client.post("/precheck/batch", json=batch_payload)
        if resp.status_code != 200:
            print(f"trial {t}: batch failed {resp.status_code} {resp.text}")
            return 1
        body = resp.json()

        # baseline 等价
        single_base = client.post("/precheck", json=payload).json()
        if body["baseline"]["report"] != single_base:
            print(f"trial {t}: baseline mismatch")
            return 1

        for v in body["variants"]:
            m = v["modification"]
            # rerun_groups 真值
            gid = next(
                c["group_id"]
                for rt in payload["ranks"] if rt["rank"] == m["rank"]
                for i, c in enumerate(rt["calls"]) if i == m["call_index"]
            )
            expected_rerun = sorted(comp_truth[comp_of[gid]])
            if v["rerun_groups"] != expected_rerun:
                print(f"trial {t}: rerun_groups {v['rerun_groups']} != {expected_rerun}")
                return 1
            # 改后整份清单单独提交
            modified = {
                "groups": [dict(g, ranks=list(g["ranks"])) for g in payload["groups"]],
                "ranks": [
                    {
                        "rank": rt["rank"],
                        "calls": [dict(c) for c in rt["calls"]],
                    }
                    for rt in payload["ranks"]
                ],
            }
            for rt in modified["ranks"]:
                if rt["rank"] == m["rank"]:
                    rt["calls"][m["call_index"]]["numel"] = m["numel"]
            single = client.post("/precheck", json=modified).json()
            if v["report"] != single:
                print(f"trial {t}: variant report mismatch for mod={m}")
                print("batch :", v["report"])
                print("single:", single)
                return 1
    print(f"OK: {trials} random trials, all batch reports identical to single submissions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
