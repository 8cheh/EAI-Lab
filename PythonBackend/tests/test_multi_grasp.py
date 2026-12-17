from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.data.db import Database
from app.tasks import benchmark as bench


@pytest.mark.parametrize("case,count", [
    ("outside", 0), ("inside", 3), ("two", 2), ("duplicate", 2),
    ("wrong", 2), ("bumped", 2), ("missing", 2), ("held", 2),
    ("airborne", 2), ("fallen", 2), ("moving", 2), ("sliding", 2),
])
def test_multi_grasp(monkeypatch, tmp_path, case, count):
    # Same display name, different IDs. Further attempts never lift anything.
    objects = {i: dict(id=i, name="cube", color=i, kind="cube",
                       pos=[0.5, 0.1, 0.02]) for i in "abcdef"}
    held = []
    releases = []
    zone = dict(pos=[0.3, -0.2, 0.001], radius=0.05)

    def snapshot():
        return dict(objects=list(objects.values()), grasp=dict(object_ids=held),
                    tcp=dict(pos=[0.3, -0.2, 0.15]))

    def pick(color, **kwargs):
        if color in "abc":
            actual = color
            if color == "c":
                actual = {"duplicate": "a", "wrong": "f"}.get(case, color)
            objects[actual]["pos"][2] = 0.12
            held[:] = [actual]
        return {}

    def place(lab, xy, *, object_id, **kwargs):
        releases.append(object_id)
        held.clear()
        pos = objects[object_id]["pos"] = [0.3, -0.2, 0.02]
        if case == "outside" or (case == "two" and object_id == "c"):
            pos[0] = 0.351
        if object_id == "c":
            if case == "bumped":
                objects["a"]["pos"][0] = 0.4
            elif case == "missing":
                del objects["c"]
            elif case == "held":
                held.append("c")
            elif case in ("airborne", "fallen"):
                pos[2] = 0.12 if case == "airborne" else -0.1

    def step():
        if case == "sliding" and "c" in releases:
            objects["c"]["pos"][0] = 0.36
        if case == "moving" and "c" in releases:
            objects["c"]["pos"][0] = 0.61 - objects["c"]["pos"][0]

    sim = SimpleNamespace(paused=True, set_paused=Mock(), snapshot=snapshot, step_once=step)
    lab = SimpleNamespace(engine=SimpleNamespace(sim=sim), load_preset=Mock(),
                          get_scene=lambda: dict(zones=[zone]), scene=SimpleNamespace(objects=[]),
                          vision_pick=pick, medals=Mock(), _bench_streak={}, _bench_best={},
                          stats=dict(places=7, benchmarks=0), db=Database(tmp_path / "run.db"))
    monkeypatch.setattr(bench, "_park", Mock())
    monkeypatch.setattr(bench, "_place_at", place)
    monkeypatch.setattr(bench, "time", SimpleNamespace(time=bench.time.time, sleep=Mock(),
                                                     monotonic=bench.time.monotonic))
    try:
        result = bench.run_benchmark(lab, "multi_grasp")
        row, = lab.db.list_benchmarks("multi_grasp")
    finally:
        lab.db.close()
    metrics = result["metrics"]
    assert len(releases) == 3
    assert (result["success"], metrics["placed_count"], lab.stats["places"]) == (
        count >= 3, count, 7 + count)
    assert metrics["placed"] == ["cube"] * count
    assert row["metrics"] == metrics and bool(row["success"]) == result["success"]

    targets = {t["id"]: t for t in metrics["targets"]}
    assert len(targets) == len(metrics["targets"])
    assert sum(t["reason"] is None for t in targets.values()) == count
    if case == "outside":
        assert targets["a"]["distance_m"] == pytest.approx(0.051)
        assert targets["a"]["reason"] == "outside_zone"
    elif case == "bumped":
        assert targets["a"]["reason"] == "outside_zone"
    elif case in ("wrong", "duplicate"):
        assert targets["c"]["reason"] == "wrong_object"
        assert targets["c"]["lifted_ids"] == ["a" if case == "duplicate" else "f"]
    elif case == "moving":
        assert targets["c"]["reason"] == "unstable"
    elif case == "missing":
        assert targets["c"]["distance_m"] is None
