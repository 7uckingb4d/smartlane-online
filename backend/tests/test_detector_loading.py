import numpy as np
import pytest

from app.vision import detector


@pytest.mark.parametrize(
    "extension",
    [".onnx", ".pt"],
)
def test_detector_disables_opencv_dnn(monkeypatch, tmp_path, extension):
    model_path = tmp_path / f"model{extension}"
    model_path.touch()

    class FakeYOLO:
        def __init__(self, path):
            self.path = path
            self.predict_calls = []

        def predict(self, **kwargs):
            self.predict_calls.append(kwargs)
            return []

    model = FakeYOLO(str(model_path.resolve()))
    monkeypatch.setattr(detector, "YOLO", lambda path: model)
    yolo_detector = detector.YOLODetector(model_path)

    yolo_detector.warmup()
    assert model.path == str(model_path.resolve())
    assert model.predict_calls[0]["dnn"] is False

    assert yolo_detector.predict(np.zeros((32, 32, 3), dtype=np.uint8)) == []
    assert model.predict_calls[1]["dnn"] is False
