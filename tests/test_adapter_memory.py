from insight_learning import adapter_bridge
from insight_learning.adapter_bridge import TrainedAdapter


def test_claiming_runtime_slot_releases_previous_adapter(tmp_path):
    adapter_bridge._active_adapter = None
    first = TrainedAdapter("finance", tmp_path / "finance", "v1")
    second = TrainedAdapter("myntra", tmp_path / "myntra", "v1")
    first._model, first._tokenizer = object(), object()
    second._model, second._tokenizer = object(), object()

    first._claim_runtime_slot()
    second._claim_runtime_slot()

    assert first._model is None
    assert first._tokenizer is None
    assert second._model is not None
    assert second._tokenizer is not None
