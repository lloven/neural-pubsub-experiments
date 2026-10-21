"""The encoder inference server: one ONNX Runtime session per model, a pool of
P threads, inputs built from a seed, sequential passes above the model's
maximum length, and a server-side concurrency counter and thread-seconds
account on ``/metrics``.

The model is a tiny random ONNX encoder built in the test (embedding lookup,
mean pool, linear head), so the tests exercise the real runtime path.
"""

from __future__ import annotations

import asyncio
import hashlib
import statistics
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ort = pytest.importorskip("onnxruntime", reason="server tests need onnxruntime")
onnx = pytest.importorskip("onnx", reason="the tiny model fixture needs onnx")

from httpx import ASGITransport, AsyncClient  # noqa: E402

from src.inference import server as srv  # noqa: E402

VOCAB, HIDDEN, CLASSES = 512, 64, 3


def build_tiny_encoder(path: Path, *, seed: int = 0) -> str:
    """Write a tiny random encoder classifier; return its sha256."""
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(seed)
    emb = numpy_helper.from_array(
        rng.standard_normal((VOCAB, HIDDEN)).astype(np.float32), "emb")
    w1 = numpy_helper.from_array(
        rng.standard_normal((HIDDEN, HIDDEN)).astype(np.float32), "w1")
    head = numpy_helper.from_array(
        rng.standard_normal((HIDDEN, CLASSES)).astype(np.float32), "head")
    axes = numpy_helper.from_array(np.array([1], dtype=np.int64), "axes")
    nodes = [
        helper.make_node("Gather", ["emb", "input_ids"], ["h0"]),
        helper.make_node("MatMul", ["h0", "w1"], ["h1"]),      # per-token work
        helper.make_node("Tanh", ["h1"], ["h2"]),
        helper.make_node("ReduceMean", ["h2", "axes"], ["pooled"], keepdims=0),
        helper.make_node("MatMul", ["pooled", "head"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes, "tiny_encoder",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, "seq"]),
         helper.make_tensor_value_info("attention_mask", TensorProto.INT64,
                                       [1, "seq"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, CLASSES])],
        initializer=[emb, w1, head, axes],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.save(model, str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tiny_spec(tmp_path: Path, *, max_length: int = 64, sha: str | None = None):
    path = tmp_path / "tiny.onnx"
    real = build_tiny_encoder(path)
    return srv.ModelSpec(name="tiny", path=str(path), sha256=sha or real,
                         max_length=max_length, vocab_size=VOCAB), real


async def _post(app, body):
    async with AsyncClient(transport=ASGITransport(app=app),
                           base_url="http://test") as c:
        r = await c.post("/v1/decide", json=body)
        r.raise_for_status()
        return r.json()


def test_decide_returns_pinned_sha256(tmp_path):
    spec, real = tiny_spec(tmp_path)
    server = srv.InferenceServer({"tiny": srv.OnnxModel(spec)}, p=1)
    out = asyncio.run(_post(server.app, {"model": "tiny", "n_tokens": 32,
                                         "seed": 7}))
    assert out["model_sha256"] == real
    assert set(out) == {"label", "probs", "n_tokens", "model_sha256", "service_ms", "t_start", "t_end"}
    assert out["n_tokens"] == 32 and len(out["probs"]) == CLASSES
    assert sum(out["probs"]) == pytest.approx(1.0, abs=1e-5)
    # same seed, same decision: inputs are built from the seed alone
    again = asyncio.run(_post(server.app, {"model": "tiny", "n_tokens": 32,
                                           "seed": 7}))
    assert again["probs"] == pytest.approx(out["probs"])

    # a model file that does not match its pin refuses to load
    bad, _ = tiny_spec(tmp_path, sha="0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        srv.OnnxModel(bad)


def test_decide_reports_its_busy_interval(tmp_path):
    """G-e: the call's busy interval on the server's wall clock, as the server books it (``book(t0, t1)``)."""
    spec, _ = tiny_spec(tmp_path)
    server = srv.InferenceServer({"tiny": srv.OnnxModel(spec)}, p=1, epoch_s=3600.0)
    before = time.time()
    out = asyncio.run(_post(server.app, {"model": "tiny", "n_tokens": 32, "seed": 7}))
    after = time.time()
    assert before <= out["t_start"] <= out["t_end"] <= after
    assert out["t_end"] - out["t_start"] >= out["service_ms"] / 1000.0 - 1e-6
    busy = sum(e["busy_s"] for e in server.metrics()["epochs"])
    assert busy == pytest.approx(out["t_end"] - out["t_start"])


def test_session_runs_single_threaded(tmp_path):
    spec, _ = tiny_spec(tmp_path)
    opts = srv.OnnxModel(spec).session_options
    assert opts.intra_op_num_threads == 1
    assert opts.inter_op_num_threads == 1


def _median_ms(model, n_tokens, calls=7):
    return statistics.median(model.decide(n_tokens, seed=s)["service_ms"]
                             for s in range(calls))


def test_service_time_grows_with_tokens(tmp_path):
    spec, _ = tiny_spec(tmp_path, max_length=64)
    model = srv.OnnxModel(spec)
    model.decide(64, seed=0)                       # warm the session
    short, long = _median_ms(model, 64), _median_ms(model, 64 * 32)
    assert long > 3 * short


def test_passes_split_at_max_length(tmp_path):
    spec, _ = tiny_spec(tmp_path, max_length=64)
    model = srv.OnnxModel(spec)
    lengths = []
    real_run = model.run_pass

    def spy(ids):
        lengths.append(ids.shape[1])
        return real_run(ids)

    model.run_pass = spy
    model.decide(150, seed=3)
    assert lengths == [64, 64, 22]
    lengths.clear()
    model.decide(64, seed=3)
    assert lengths == [64]


def test_inputs_are_deterministic_and_in_vocab():
    a = srv.build_input_ids(seed=5, n_tokens=100, vocab_size=VOCAB)
    b = srv.build_input_ids(seed=5, n_tokens=100, vocab_size=VOCAB)
    assert a.dtype == np.int64 and a.shape == (100,)
    assert (a == b).all()
    assert a.min() >= 0 and a.max() < VOCAB
    assert not (a == srv.build_input_ids(seed=6, n_tokens=100,
                                         vocab_size=VOCAB)).all()


class _SlowModel:
    """A stand-in model whose pass takes 20 ms and counts overlapping passes."""

    sha256, max_length, vocab_size = "f" * 64, 512, VOCAB

    def __init__(self):
        self.live = self.peak = 0
        self._lock = threading.Lock()

    def decide(self, n_tokens, seed):
        with self._lock:
            self.live += 1
            self.peak = max(self.peak, self.live)
        t0 = time.perf_counter()
        time.sleep(0.02)
        with self._lock:
            self.live -= 1
        return {"label": 0, "probs": [1.0], "n_tokens": n_tokens,
                "model_sha256": self.sha256,
                "service_ms": (time.perf_counter() - t0) * 1000.0}


def test_server_concurrency_never_exceeds_P():
    model = _SlowModel()
    server = srv.InferenceServer({"slow": model}, p=3, epoch_s=1000.0)

    async def main():
        async with AsyncClient(transport=ASGITransport(app=server.app),
                               base_url="http://test") as c:
            rs = await asyncio.gather(*(
                c.post("/v1/decide", json={"model": "slow", "n_tokens": 8,
                                           "seed": i}) for i in range(12)))
            assert all(r.status_code == 200 for r in rs)
            return (await c.get("/metrics")).json()

    m = asyncio.run(main())
    assert model.peak == 3                     # reached P, never above it
    assert m["p"] == 3
    assert m["max_concurrency"] == 3
    assert m["in_flight"] == 0
    assert m["calls"] == 12
    # G-a: busy thread-seconds in an epoch stay within P x epoch_s
    (epoch,) = m["epochs"]
    # time.sleep(0.02) is a floor, not a duration: load stretches it without bound, so only the floor is asserted
    # (a server that under-books busy time fails it); the upper bound is the capacity line below.
    assert epoch["busy_s"] >= 12 * 0.02 * 0.95
    assert epoch["busy_s"] <= epoch["capacity_thread_s"]
    assert epoch["capacity_thread_s"] == pytest.approx(3 * 1000.0)


def test_busy_time_is_split_across_epoch_boundaries():
    server = srv.InferenceServer({"slow": _SlowModel()}, p=1, epoch_s=1.0,
                                 epoch_t0=0.0)
    server.book(9.5, 10.75)
    by_k = {e["k"]: e["busy_s"] for e in server.metrics()["epochs"]}
    assert by_k == {9: pytest.approx(0.5), 10: pytest.approx(0.75)}


def test_unknown_model_is_a_404(tmp_path):
    server = srv.InferenceServer({"slow": _SlowModel()}, p=1)

    async def main():
        async with AsyncClient(transport=ASGITransport(app=server.app),
                               base_url="http://test") as c:
            return await c.post("/v1/decide", json={"model": "nope",
                                                    "n_tokens": 8, "seed": 0})

    assert asyncio.run(main()).status_code == 404


def _save(graph, path: Path) -> str:
    from onnx import helper
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.save(model, str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_embedding_encoder(path: Path) -> str:
    """verdict-small's signature: outputs token_embeddings (1, L, H) first, then sentence_embedding (1, H)."""
    from onnx import TensorProto, helper, numpy_helper

    emb = numpy_helper.from_array(
        np.random.default_rng(1).standard_normal((VOCAB, HIDDEN)).astype(np.float32), "emb")
    axes = numpy_helper.from_array(np.array([1], dtype=np.int64), "axes")
    graph = helper.make_graph(
        [helper.make_node("Gather", ["emb", "input_ids"], ["token_embeddings"]),
         helper.make_node("ReduceMean", ["token_embeddings", "axes"], ["sentence_embedding"], keepdims=0)],
        "embedding_encoder",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, "seq"]),
         helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [1, "seq"])],
        [helper.make_tensor_value_info("token_embeddings", TensorProto.FLOAT, [1, "seq", HIDDEN]),
         helper.make_tensor_value_info("sentence_embedding", TensorProto.FLOAT, [1, HIDDEN])],
        initializer=[emb, axes])
    return _save(graph, path)


def build_option_head(path: Path) -> str:
    """WaterSheep's signature: option_positions and option_mask [1, options]; logits = positions x mask."""
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Mul", ["option_positions", "option_mask"], ["pm"]),
         helper.make_node("Cast", ["pm"], ["logits"], to=TensorProto.FLOAT)],
        "option_head",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, "seq"]),
         helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [1, "seq"]),
         helper.make_tensor_value_info("option_positions", TensorProto.INT64, [1, "options"]),
         helper.make_tensor_value_info("option_mask", TensorProto.INT64, [1, "options"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, "options"])])
    return _save(graph, path)


def test_embedding_model_decides_on_the_pooled_output(tmp_path):
    path = tmp_path / "emb.onnx"
    sha = build_embedding_encoder(path)
    model = srv.OnnxModel(srv.ModelSpec(name="emb", path=str(path), sha256=sha, max_length=64, vocab_size=VOCAB))
    ids = srv.build_input_ids(3, 40, VOCAB)[None, :]
    row = model.run_pass(ids)
    emb = np.random.default_rng(1).standard_normal((VOCAB, HIDDEN)).astype(np.float32)
    assert row == pytest.approx(emb[ids[0]].mean(axis=0), abs=1e-5)   # sentence_embedding, not token 0
    out = model.decide(150, seed=3)
    assert len(out["probs"]) == HIDDEN and np.isfinite(out["probs"]).all()


@pytest.mark.parametrize("options", [None, 6])
def test_option_inputs_get_spaced_positions_and_a_full_mask(tmp_path, options):
    path = tmp_path / "opt.onnx"
    sha = build_option_head(path)
    kw = {} if options is None else {"options": options}
    model = srv.OnnxModel(srv.ModelSpec(name="opt", path=str(path), sha256=sha, max_length=64,
                                        vocab_size=VOCAB, **kw))
    k = options or 4
    row = model.run_pass(srv.build_input_ids(0, 50, VOCAB)[None, :])
    assert list(row) == list(np.linspace(0, 49, k).astype(np.int64))  # evenly spaced, all unmasked
    out = model.decide(150, seed=3)                                    # the last pass is 22 tokens
    assert len(out["probs"]) == k and np.isfinite(out["probs"]).all()


def test_models_yaml_round_trip(tmp_path):
    spec, real = tiny_spec(tmp_path)
    (tmp_path / "models.yaml").write_text(
        "schema: nps.models/1\n"
        "models:\n"
        f"  tiny: {{path: tiny.onnx, sha256: {real}, max_length: 64,"
        f" vocab_size: {VOCAB}, options: 7}}\n"
        "stage_types:\n  predict: tiny\n  detect: tiny\n")
    cfg = srv.load_models_yaml(tmp_path / "models.yaml")
    assert cfg.models["tiny"].sha256 == real
    assert cfg.models["tiny"].options == 7
    assert Path(cfg.models["tiny"].path) == tmp_path / "tiny.onnx"  # relative to the file
    assert cfg.stage_types == {"predict": "tiny", "detect": "tiny"}
    assert cfg.sha256_for("detect") == real


def test_models_yaml_rejects_unknown_model_and_bad_sha(tmp_path):
    p = tmp_path / "models.yaml"
    p.write_text("schema: nps.models/1\nmodels:\n  a: {path: a.onnx, sha256: xyz}\n"
                 "stage_types: {}\n")
    with pytest.raises(ValueError, match="sha256"):
        srv.load_models_yaml(p)
    p.write_text("schema: nps.models/1\nmodels: {}\nstage_types: {predict: a}\n")
    with pytest.raises(ValueError, match="unknown model"):
        srv.load_models_yaml(p)


def test_committed_models_yaml_parses():
    root = Path(__file__).resolve().parents[1]
    cfg = srv.load_models_yaml(root / "deploy" / "models.yaml")
    assert set(cfg.models) == {"verdict-small"}         # the bench's choice on every VM
    assert Path(cfg.models["verdict-small"].path) == root / "deploy" / "models" / "verdict-small.int8.onnx"
    assert cfg.models["verdict-small"].vocab_size == 250037
    assert cfg.stage_types == {st: "verdict-small" for st in (
        "aggregate", "detect", "feature_extract", "fuse", "predict", "preprocess", "report")}


def test_default_bind_is_loopback():
    args = srv.parse_args(["--models", "m.yaml", "--p", "2"])
    assert (args.host, args.port, args.p) == ("127.0.0.1", 18080, 2)
