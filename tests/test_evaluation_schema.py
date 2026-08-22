import json

import pytest

from app.evaluation.schema import BenchmarkTask, load_benchmark


def write_benchmark(tmp_path, tasks):
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps({"version": "test-1.0", "tasks": tasks}), encoding="utf-8")
    return path


def test_load_benchmark_basic(tmp_path):
    path = write_benchmark(
        tmp_path,
        [
            {"id": "t1", "category": "arithmetic", "prompt": "What is 2+2?", "expected_behavior": "answer 4"},
        ],
    )

    benchmark = load_benchmark(path)

    assert benchmark.version == "test-1.0"
    assert len(benchmark.tasks) == 1
    assert benchmark.tasks[0].id == "t1"


def test_load_benchmark_defaults_applied(tmp_path):
    path = write_benchmark(
        tmp_path, [{"id": "t1", "category": "x", "prompt": "p", "expected_behavior": "b"}]
    )

    task = load_benchmark(path).tasks[0]

    assert task.expected_tools == []
    assert task.requires_memory is False
    assert task.requires_rag is False
    assert task.difficulty == "easy"
    assert task.setup == []
    assert task.open_ended is False


def test_load_benchmark_full_fields(tmp_path):
    path = write_benchmark(
        tmp_path,
        [
            {
                "id": "t1", "category": "long_term_memory", "prompt": "p", "expected_behavior": "b",
                "expected_tools": [], "expected_answer_contains": ["teal"],
                "expected_context_contains": ["teal"], "requires_memory": True,
                "difficulty": "medium",
                "setup": [{"type": "memory_add", "content": "favorite color is teal", "category": "preference"}],
            }
        ],
    )

    task = load_benchmark(path).tasks[0]

    assert task.requires_memory is True
    assert task.expected_answer_contains == ["teal"]
    assert task.setup[0].type == "memory_add"
    assert task.setup[0].content == "favorite color is teal"
    assert task.setup[0].category == "preference"


def test_load_benchmark_rejects_duplicate_ids(tmp_path):
    path = write_benchmark(
        tmp_path,
        [
            {"id": "dup", "category": "x", "prompt": "p1", "expected_behavior": "b"},
            {"id": "dup", "category": "x", "prompt": "p2", "expected_behavior": "b"},
        ],
    )

    with pytest.raises(ValueError, match="duplicate"):
        load_benchmark(path)


def test_load_real_benchmark_file():
    """Sanity check against the actual shipped benchmark -- catches
    schema drift between benchmark.json and BenchmarkTask."""
    benchmark = load_benchmark("app/evaluation/benchmark.json")

    assert len(benchmark.tasks) >= 20
    ids = [t.id for t in benchmark.tasks]
    assert len(ids) == len(set(ids))
    categories = {t.category for t in benchmark.tasks}
    assert len(categories) >= 10  # roughly one per instruction category A-L


def test_benchmark_task_from_dict_minimal():
    task = BenchmarkTask.from_dict({"id": "x", "category": "c", "prompt": "p", "expected_behavior": "b"})
    assert task.id == "x"
    assert task.acceptable_extra_tools == []
    assert task.expect_no_retrieval is False
