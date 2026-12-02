import threading
import time

import numpy as np

from app.vision.inference import CameraInferenceRunner, VehicleTracker


class FakeCamera:
    def __init__(self):
        self.sequence = 0
        self.lock = threading.Lock()

    def next_detection_frame(self, after_sequence, timeout=1.0):
        with self.lock:
            if self.sequence <= after_sequence:
                self.sequence += 1
                return None
            sequence = self.sequence
            self.sequence += 1
        return sequence, np.zeros((32, 32, 3), dtype=np.uint8)


class FakeDetector:
    def predict(self, frame):
        time.sleep(0.01)
        return [
            {
                "class_id": 2,
                "class_name": "car",
                "confidence": 0.9,
                "bbox": {"x1": 0.0, "y1": 0.0, "x2": 10.0, "y2": 10.0},
            }
        ]

    def status(self):
        return {"loaded": True}


def test_runner_keeps_latest_result_and_stops_camera():
    camera = FakeCamera()
    detector = FakeDetector()
    runner = CameraInferenceRunner(detector, inference_fps=100.0)

    runner.attach_camera(7, camera)

    for _ in range(50):
        result = runner.latest(7)
        if result is not None and result["detections"]:
            break
        time.sleep(0.01)

    assert result is not None
    assert result["camera_id"] == 7
    assert result["detections"][0]["class_name"] == "car"
    assert result["detections"][0]["vehicle_class"] == "4W"
    assert result["detections"][0]["track_id"] == 1
    assert runner.status()["active_camera_ids"] == [7]
    assert runner.status()["inference_fps"] == 100.0

    runner.stop(7)
    assert runner.latest(7) is None
    assert runner.status()["active_camera_ids"] == []


def test_runner_fairly_schedules_two_cameras_and_reports_achieved_rate():
    class AlwaysReadyCamera:
        def __init__(self, camera_id):
            self.camera_id = camera_id

        def next_detection_frame(self, after_sequence, timeout=1.0):
            return after_sequence + 1, np.full(
                (1, 1, 3),
                self.camera_id,
                dtype=np.uint8,
            )

    class RecordingDetector(FakeDetector):
        def __init__(self):
            self.camera_ids = []
            self.thread_ids = set()
            self.lock = threading.Lock()

        def predict(self, frame):
            time.sleep(0.005)
            with self.lock:
                self.camera_ids.append(int(frame[0, 0, 0]))
                self.thread_ids.add(threading.get_ident())
            return []

    detector = RecordingDetector()
    runner = CameraInferenceRunner(detector, inference_fps=1000.0)
    runner.sync(
        {1, 2},
        {1: AlwaysReadyCamera(1), 2: AlwaysReadyCamera(2)},
    )

    deadline = time.monotonic() + 2.0
    while len(detector.camera_ids) < 20 and time.monotonic() < deadline:
        time.sleep(0.005)

    status = runner.status()
    counts = {
        camera_id: detector.camera_ids.count(camera_id)
        for camera_id in (1, 2)
    }

    runner.stop_all()

    assert counts[1] >= 5
    assert counts[2] >= 5
    assert abs(counts[1] - counts[2]) <= 1
    assert len(detector.thread_ids) == 1
    assert status["inference_fps"] == 1000.0
    assert status["actual_inference_fps"] > 0
    assert status["camera_results"]["1"]["actual_inference_fps"] > 0
    assert status["camera_results"]["2"]["inference_duration_ms"] > 0


def test_sync_restarts_inference_after_camera_sequence_resets():
    class ResettableCamera:
        def __init__(self):
            self.sequence = 0
            self.condition = threading.Condition()

        def next_detection_frame(self, after_sequence, timeout=1.0):
            with self.condition:
                available = self.condition.wait_for(
                    lambda: self.sequence > after_sequence,
                    timeout=timeout,
                )
                if not available:
                    return None
                return self.sequence, np.zeros((32, 32, 3), dtype=np.uint8)

        def advance_frame(self):
            with self.condition:
                self.sequence += 1
                self.condition.notify_all()

    runner = CameraInferenceRunner(FakeDetector(), inference_fps=100.0)
    camera = ResettableCamera()
    runner.sync({7}, {7: camera})

    for sequence in range(1, 6):
        camera.advance_frame()
        for _ in range(50):
            result = runner.latest(7)
            if result is not None and result["frame_sequence"] == sequence:
                break
            time.sleep(0.01)
        assert result is not None and result["frame_sequence"] == sequence

    with camera.condition:
        camera.sequence = 0
    runner.sync({7}, {7: camera}, restart_camera_ids={7})

    camera.advance_frame()
    for _ in range(50):
        result = runner.latest(7)
        if result is not None and result["frame_sequence"] == 1:
            break
        time.sleep(0.01)
    assert result is not None and result["frame_sequence"] == 1
    runner.stop_all()


def test_vehicle_tracker_preserves_ids_during_motion_and_brief_misses():
    tracker = VehicleTracker()
    detection = {
        "class_id": 2,
        "class_name": "car",
        "confidence": 0.9,
        "bbox": {"x1": 0.0, "y1": 0.0, "x2": 20.0, "y2": 20.0},
    }

    first = tracker.update([detection])[0]
    moved = tracker.update(
        [{
            **detection,
            "bbox": {"x1": 8.0, "y1": 0.0, "x2": 28.0, "y2": 20.0},
        }]
    )[0]
    tracker.update([])
    reacquired = tracker.update(
        [{
            **detection,
            "bbox": {"x1": 20.0, "y1": 0.0, "x2": 40.0, "y2": 20.0},
        }]
    )[0]

    assert first["track_id"] == moved["track_id"] == reacquired["track_id"]


def test_vehicle_tracker_smooths_labels_across_class_id_changes():
    tracker = VehicleTracker()
    car = {
        "class_id": 2,
        "class_name": "car",
        "confidence": 0.9,
        "bbox": {"x1": 0.0, "y1": 0.0, "x2": 20.0, "y2": 20.0},
    }
    truck = {
        **car,
        "class_id": 7,
        "class_name": "truck",
    }

    first = tracker.update([car], timestamp=0.0)[0]
    flicker = tracker.update([truck], timestamp=0.1)[0]
    recovered = tracker.update([car], timestamp=0.2)[0]

    assert first["class_name"] == first["raw_class_name"] == "car"
    assert first["yolo_class_id"] == 2
    assert first["yolo_class_name"] == "car"
    assert flicker["track_id"] == first["track_id"]
    assert flicker["class_name"] == "car"
    assert flicker["class_id"] == 7
    assert flicker["raw_class_name"] == "truck"
    assert recovered["class_name"] == "car"
    assert recovered["raw_class_name"] == "car"
    assert recovered["yolo_class_id"] == 2
    assert recovered["yolo_class_name"] == "car"

    smoothed = recovered
    for step in range(3, 16):
        smoothed = tracker.update([truck], timestamp=step / 10)[0]

    assert smoothed["track_id"] == first["track_id"]
    assert smoothed["class_id"] == 7
    assert smoothed["class_name"] == "truck"
    assert smoothed["raw_class_name"] == "truck"
    assert smoothed["yolo_class_id"] == 7
    assert smoothed["yolo_class_name"] == "truck"

    flicker_back = tracker.update([car], timestamp=1.6)[0]
    assert flicker_back["track_id"] == first["track_id"]
    assert flicker_back["class_id"] == 2
    assert flicker_back["class_name"] == "truck"
    assert flicker_back["raw_class_name"] == "car"


def test_vehicle_tracker_associates_low_confidence_detections():
    tracker = VehicleTracker()
    detection = {
        "class_id": 2,
        "class_name": "car",
        "confidence": 0.9,
        "bbox": {"x1": 0.0, "y1": 0.0, "x2": 10.0, "y2": 10.0},
    }

    first = tracker.update([detection])[0]
    low_confidence = tracker.update(
        [{
            **detection,
            "confidence": 0.15,
            "bbox": {"x1": 2.0, "y1": 0.0, "x2": 12.0, "y2": 10.0},
        }]
    )[0]

    assert low_confidence["track_id"] == first["track_id"]


def test_runner_computes_one_embedding_after_a_local_track_is_observed():
    class ReIDDetector(FakeDetector):
        def __init__(self):
            self.embedding_calls = []

        def embed_detections(self, frame, detections):
            self.embedding_calls.append(len(detections))
            return [
                np.asarray([1.0, 0.0], dtype=np.float32)
                for _ in detections
            ]

    detector = ReIDDetector()
    runner = CameraInferenceRunner(detector, inference_fps=100.0)
    runner.attach_camera(7, FakeCamera(), region="North End")

    for _ in range(100):
        result = runner.latest(7)
        if (
            result is not None
            and result["inferences_completed"] >= 5
            and runner.pending_events()
        ):
            break
        time.sleep(0.01)
    runner.stop_all()

    assert detector.embedding_calls == [1]
    assert runner.pending_events()[0]["class_code"] == "4W"


def test_vehicle_tracker_reports_unconfirmed_detections_with_stable_ids():
    tracker = VehicleTracker()
    first = {
        "class_id": 2,
        "class_name": "car",
        "confidence": 0.9,
        "bbox": {"x1": 0.0, "y1": 0.0, "x2": 10.0, "y2": 10.0},
    }
    second = {
        **first,
        "bbox": {"x1": 100.0, "y1": 0.0, "x2": 110.0, "y2": 10.0},
    }

    tracker.update([first])
    new_detection = tracker.update([first, second])
    confirmed = tracker.update([first, second])

    assert len(new_detection) == 2
    assert new_detection[0]["track_id"] != new_detection[1]["track_id"]
    assert confirmed[1]["track_id"] == new_detection[1]["track_id"]


def test_vehicle_tracker_uses_fps_scaled_buffer_and_resets():
    tracker = VehicleTracker(inference_fps=10.0)
    detection = {
        "class_id": 2,
        "class_name": "car",
        "confidence": 0.9,
        "bbox": {"x1": 0.0, "y1": 0.0, "x2": 10.0, "y2": 10.0},
    }
    first_id = tracker.update([detection])[0]["track_id"]

    assert tracker.track_buffer == 15
    assert VehicleTracker(inference_fps=12.5).track_buffer == 19

    for _ in range(tracker.track_buffer + 1):
        tracker.update([])
    truck = {**detection, "class_id": 7, "class_name": "truck"}
    expired = tracker.update([truck])[0]
    assert expired["track_id"] != first_id
    assert expired["class_name"] == "truck"

    tracker.reset()
    reset_detection = tracker.update([detection])[0]
    assert reset_detection["track_id"] == 1
    assert reset_detection["class_name"] == "car"


def test_runner_creates_an_independent_tracker_for_each_camera():
    runner = CameraInferenceRunner(FakeDetector(), inference_fps=10.0)
    first_camera = runner._new_camera_state(1, FakeCamera())
    second_camera = runner._new_camera_state(2, FakeCamera())

    assert first_camera.tracker is not second_camera.tracker
    assert first_camera.tracker.track_buffer == 15
    assert second_camera.tracker.track_buffer == 15


def test_vehicle_tracker_filters_nonvehicles_and_tracks_distinct_vehicles():
    tracker = VehicleTracker()
    detections = [
        {
            "class_id": 2,
            "class_name": "car",
            "confidence": 0.9,
            "bbox": {"x1": 0.0, "y1": 0.0, "x2": 10.0, "y2": 10.0},
        },
        {
            "class_id": 3,
            "class_name": "motorcycle",
            "confidence": 0.9,
            "bbox": {"x1": 100.0, "y1": 0.0, "x2": 110.0, "y2": 10.0},
        },
        {
            "class_id": 0,
            "class_name": "person",
            "confidence": 0.9,
            "bbox": {"x1": 0.0, "y1": 0.0, "x2": 10.0, "y2": 10.0},
        },
    ]

    tracked = tracker.update(detections, timestamp=0.0)
    reordered = tracker.update(
        [detections[1], detections[0]],
        timestamp=0.1,
    )

    assert len(tracked) == 2
    assert tracked[0]["vehicle_class"] == "4W"
    assert tracked[0]["class_name"] == "car"
    assert tracked[1]["vehicle_class"] == "2W"
    assert reordered[0]["track_id"] == tracked[1]["track_id"]
    assert reordered[1]["track_id"] == tracked[0]["track_id"]


def test_vehicle_track_label_histories_are_camera_local():
    runner = CameraInferenceRunner(FakeDetector(), inference_fps=10.0)
    first_camera = runner._new_camera_state(1, FakeCamera())
    second_camera = runner._new_camera_state(2, FakeCamera())
    car = {
        "class_id": 2,
        "class_name": "car",
        "confidence": 0.9,
        "bbox": {"x1": 0.0, "y1": 0.0, "x2": 10.0, "y2": 10.0},
    }
    truck = {**car, "class_id": 7, "class_name": "truck"}

    first_result = first_camera.tracker.update([car], timestamp=0.0)[0]
    second_result = second_camera.tracker.update([truck], timestamp=0.0)[0]
    first_again = first_camera.tracker.update([car], timestamp=0.1)[0]

    assert first_result["track_id"] == second_result["track_id"] == 1
    assert first_again["class_name"] == "car"
    assert second_result["class_name"] == "truck"
