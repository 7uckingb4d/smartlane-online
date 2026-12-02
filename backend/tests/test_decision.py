from threading import RLock

from app.logic.decision import DecisionModule


class FakeConnection:
    def __init__(self):
        self.commits = 0
        self.rollbacks = 0

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


class FakeCursor:
    def __init__(self, rows):
        self.rows = iter(rows)
        self.queries = []

    def execute(self, query):
        self.queries.append(query)

    def fetchall(self):
        return next(self.rows)


def configured_module(pairing_rules=None):
    module = DecisionModule(
        [
            {
                "class_id": 1,
                "class_code": "2W",
                "class_label": "Two-wheeler",
                "priority": 1,
            },
            {
                "class_id": 2,
                "class_code": "4W",
                "class_label": "Four-wheeler",
                "priority": 2,
            },
        ],
        pairing_rules
        if pairing_rules is not None
        else [
            {
                "rule_id": 1,
                "class_a_id": 1,
                "class_b_id": 1,
                "allowed": True,
            }
        ],
    )
    module.update_camera_slots(
        [
            {"slot_id": 1, "region": "North End", "camera_id": 7},
            {"slot_id": 2, "region": "South End", "camera_id": 8},
        ]
    )
    return module


def inference_status(detections, *, timestamp=100.0, status="ok"):
    return {
        "camera_results": {
            "7": {
                "camera_id": 7,
                "timestamp": timestamp,
                "status": status,
                "detections": detections,
            }
        }
    }


def detection(track_id, *, confidence=0.9, vehicle_class="4W"):
    return {
        "track_id": track_id,
        "vehicle_class": vehicle_class,
        "class_name": "car" if vehicle_class == "4W" else "motorcycle",
        "confidence": confidence,
    }


def paired_status(north=(), south=(), *, timestamp=100.0, south_status="ok"):
    return {
        "camera_results": {
            "7": {
                "camera_id": 7,
                "timestamp": timestamp,
                "status": "ok",
                "inference_fps": 10.0,
                "detections": list(north),
            },
            "8": {
                "camera_id": 8,
                "timestamp": timestamp,
                "status": south_status,
                "inference_fps": 10.0,
                "detections": list(south) if south_status == "ok" else [],
            },
        },
        "inference_fps": 10.0,
    }


def test_load_fetches_vehicle_classes_and_pairing_rules_once():
    connection = FakeConnection()
    cursor = FakeCursor(
        [
            [
                {
                    "class_id": 1,
                    "class_code": "2W",
                    "class_label": "Two-wheeler",
                    "priority": 1,
                }
            ],
            [
                {
                    "rule_id": 1,
                    "class_a_id": 1,
                    "class_b_id": 1,
                    "allowed": True,
                }
            ],
            [
                {"slot_id": 1, "region": "North End", "camera_id": 7},
                {"slot_id": 2, "region": "South End", "camera_id": 8},
            ],
            [
                {"setting_key": "red_clearance_s", "setting_value": "5"},
                {"setting_key": "min_green_s", "setting_value": "10"},
            ],
        ]
    )

    module = DecisionModule.load(connection, cursor, RLock())

    assert len(cursor.queries) == 4
    assert "FROM vehicle_classes" in cursor.queries[0]
    assert "FROM pairing_rules" in cursor.queries[1]
    assert "FROM road_ends" in cursor.queries[2]
    assert "FROM system_settings" in cursor.queries[3]
    assert module.clearance_seconds == 5
    assert module.min_green_seconds == 10
    assert module.vehicle_classes["2W"]["priority"] == 1
    assert module.pairing_rules[(1, 1)] is True
    assert module._camera_ids_by_end == {"north": 7, "south": 8}
    assert connection.commits == 1


def test_pairing_rules_match_in_either_direction():
    module = configured_module(
        [{"rule_id": 1, "class_a_id": 1, "class_b_id": 2, "allowed": True}]
    )

    assert module.pairing_rules[(1, 2)] is True
    assert module.pairing_rules[(2, 1)] is True


def test_update_pairing_rules_and_settings_apply_without_reload():
    module = configured_module()

    module.update_pairing_rules(
        [{"rule_id": 2, "class_a_id": 1, "class_b_id": 2, "allowed": True}]
    )
    module.apply_settings({"red_clearance_s": "7", "max_green_s": "40"})

    assert module.pairing_rules[(2, 1)] is True
    assert (1, 1) not in module.pairing_rules
    assert module.clearance_seconds == 7
    assert module.max_green_seconds == 40


def test_automatic_control_starts_north_and_grants_single_detected_end():
    module = configured_module()

    initial = module.update_inference_status(paired_status(), now=100.0)
    south_arrival = module.update_inference_status(
        paired_status(south=[detection(1)], timestamp=101.0),
        now=101.0,
    )

    assert [signal["decision"] for signal in initial["traffic_control"]["signals"]] == [
        "Go",
        "Wait",
    ]
    assert initial["traffic_control"]["direction"] == "North → South"
    assert [signal["decision"] for signal in south_arrival["traffic_control"]["signals"]] == [
        "Wait",
        "Go",
    ]


def test_current_queue_counts_follow_latest_camera_snapshots():
    module = configured_module()

    module.update_inference_status(
        paired_status(
            north=[detection(1)],
            south=[detection(2)],
        )
    )

    assert module.current_queue_counts() == (1, 1)


def test_allowed_pair_grants_both_ends_and_conflict_uses_class_priority():
    module = configured_module()

    allowed = module.update_inference_status(
        paired_status(
            north=[detection(1, vehicle_class="2W")],
            south=[detection(2, vehicle_class="2W")],
        ),
        now=100.0,
    )
    conflict = module.update_inference_status(
        paired_status(
            north=[detection(3, vehicle_class="2W")],
            south=[detection(4, vehicle_class="4W")],
            timestamp=101.0,
        ),
        now=101.0,
    )

    assert [signal["decision"] for signal in allowed["traffic_control"]["signals"]] == [
        "Go",
        "Go",
    ]
    assert [signal["decision"] for signal in conflict["traffic_control"]["signals"]] == [
        "Wait",
        "Go",
    ]
    assert "higher-priority" in conflict["traffic_control"]["reason"]


def test_equal_priority_conflict_holds_winner_then_alternates_after_clearance():
    denied_pairing = [
        {
            "rule_id": 1,
            "class_a_id": 1,
            "class_b_id": 1,
            "allowed": False,
        }
    ]
    module = configured_module(denied_pairing)
    tied = paired_status(
        north=[detection(1, vehicle_class="2W")],
        south=[detection(2, vehicle_class="2W")],
    )

    first = module.update_inference_status(tied, now=100.0)
    repeated = module.update_inference_status(
        paired_status(
            north=[detection(1, vehicle_class="2W")],
            south=[detection(2, vehicle_class="2W")],
            timestamp=101.0,
        ),
        now=101.0,
    )
    module.update_inference_status(paired_status(timestamp=102.0), now=102.0)
    second_tie = module.update_inference_status(
        paired_status(
            north=[detection(3, vehicle_class="2W")],
            south=[detection(4, vehicle_class="2W")],
            timestamp=148.0,
        ),
        now=148.0,
    )

    assert [signal["decision"] for signal in first["traffic_control"]["signals"]] == [
        "Go",
        "Wait",
    ]
    assert [signal["decision"] for signal in repeated["traffic_control"]["signals"]] == [
        "Go",
        "Wait",
    ]
    assert [signal["decision"] for signal in second_tie["traffic_control"]["signals"]] == [
        "Wait",
        "Go",
    ]


def test_clearance_timer_holds_then_re_evaluates_queued_arrival():
    module = configured_module()
    module.update_inference_status(
        paired_status(north=[detection(1)], timestamp=100.0),
        now=100.0,
    )

    cleared = module.update_inference_status(
        paired_status(timestamp=101.0),
        now=101.0,
    )
    queued = module.update_inference_status(
        paired_status(south=[detection(2)], timestamp=105.0),
        now=105.0,
    )
    before_expiry = module.update_inference_status(
        paired_status(south=[detection(2)], timestamp=145.0),
        now=145.0,
    )
    after_expiry = module.update_inference_status(
        paired_status(south=[detection(2)], timestamp=146.0),
        now=146.0,
    )

    assert cleared["traffic_control"]["next_change_seconds"] == 45
    assert [signal["decision"] for signal in cleared["traffic_control"]["signals"]] == [
        "Go",
        "Wait",
    ]
    assert [signal["decision"] for signal in queued["traffic_control"]["signals"]] == [
        "Wait",
        "Wait",
    ]
    assert [signal["decision"] for signal in before_expiry["traffic_control"]["signals"]] == [
        "Wait",
        "Wait",
    ]
    assert [signal["decision"] for signal in after_expiry["traffic_control"]["signals"]] == [
        "Wait",
        "Go",
    ]


def test_allowed_pair_can_be_granted_during_a_clearance_timer():
    module = configured_module()
    module.update_inference_status(
        paired_status(north=[detection(1, vehicle_class="2W")]),
        now=100.0,
    )
    module.update_inference_status(paired_status(timestamp=101.0), now=101.0)

    result = module.update_inference_status(
        paired_status(
            north=[detection(2, vehicle_class="2W")],
            south=[detection(3, vehicle_class="2W")],
            timestamp=105.0,
        ),
        now=105.0,
    )

    assert [signal["decision"] for signal in result["traffic_control"]["signals"]] == [
        "Go",
        "Go",
    ]
    assert result["traffic_control"]["next_change_seconds"] is None


def test_each_granted_end_gets_its_own_clearance_timer():
    module = configured_module()
    module.update_inference_status(
        paired_status(
            north=[detection(1, vehicle_class="2W")],
            south=[detection(2, vehicle_class="2W")],
            timestamp=100.0,
        ),
        now=100.0,
    )

    north_cleared = module.update_inference_status(
        paired_status(
            south=[detection(2, vehicle_class="2W")],
            timestamp=101.0,
        ),
        now=101.0,
    )
    north_timer_expired = module.update_inference_status(
        paired_status(
            south=[detection(2, vehicle_class="2W")],
            timestamp=146.0,
        ),
        now=146.0,
    )

    assert north_cleared["traffic_control"]["next_change_seconds"] == 45
    assert [
        signal["decision"]
        for signal in north_cleared["traffic_control"]["signals"]
    ] == ["Go", "Go"]
    assert [
        signal["decision"]
        for signal in north_timer_expired["traffic_control"]["signals"]
    ] == ["Wait", "Go"]


def test_camera_failure_fails_safe_and_recommends_manual_override():
    module = configured_module()

    result = module.update_inference_status(
        paired_status(north=[detection(1)], south_status="error"),
        now=100.0,
    )

    assert result["traffic_control"]["automatic_available"] is False
    assert [signal["decision"] for signal in result["traffic_control"]["signals"]] == [
        "Wait",
        "Wait",
    ]
    assert "Manual Override is recommended" in result["traffic_control"]["warning"]
    assert result["live_detections"][0]["decision"] == "Wait"


def test_unassigned_camera_slot_fails_safe():
    module = configured_module()
    module.update_camera_slots(
        [
            {"slot_id": 1, "region": "North End", "camera_id": 7},
            {"slot_id": 2, "region": "South End", "camera_id": None},
        ]
    )

    result = module.update_inference_status(
        paired_status(),
        now=100.0,
    )

    assert result["traffic_control"]["automatic_available"] is False
    assert "No camera is assigned" in result["traffic_control"]["warning"]


def test_stale_camera_snapshot_does_not_pause_automatic_control():
    module = configured_module()
    status = paired_status(timestamp=100.0)

    result = module.update_inference_status(status, now=100.31)

    assert result["traffic_control"]["automatic_available"] is True
    assert result["traffic_control"]["warning"] is None
    assert result["traffic_control"]["signals"][0]["decision"] == "Go"


def test_missing_or_starting_camera_snapshot_does_not_pause_automatic_control():
    module = configured_module()
    missing = paired_status()
    del missing["camera_results"]["8"]
    starting = paired_status(south_status="running")

    missing_result = module.update_inference_status(missing, now=100.0)
    starting_result = module.update_inference_status(starting, now=101.0)

    assert missing_result["traffic_control"]["automatic_available"] is True
    assert starting_result["traffic_control"]["automatic_available"] is True


def test_database_fault_status_pauses_automatic_control():
    module = configured_module()
    module.update_camera_slots(
        [
            {"slot_id": 1, "region": "North End", "camera_id": 7, "status": "ONLINE"},
            {"slot_id": 2, "region": "South End", "camera_id": 8, "status": "FAULT"},
        ]
    )

    result = module.update_inference_status(paired_status(), now=100.0)

    assert result["traffic_control"]["automatic_available"] is False
    assert "currently at fault" in result["traffic_control"]["warning"]


def test_recent_detection_feed_deduplicates_tracks_and_keeps_ten():
    module = configured_module()
    snapshot = [detection(track_id) for track_id in range(12)]
    snapshot.append(detection(0))
    module.update_inference_status(
        inference_status(snapshot)
    )

    first_update = module.update_inference_status(
        inference_status(snapshot)
    )

    assert len(first_update["live_detections"]) == 10
    assert [row["detection_id"] for row in first_update["live_detections"]] == list(
        range(12, 2, -1)
    )
    assert first_update["decision_feed_available"] is True
    assert first_update["live_detections"][0]["class_code"] == "4W"
    assert first_update["live_detections"][0]["class_name"] == "car"
    assert first_update["live_detections"][0]["confidence"] == 0.9


def test_track_can_be_added_again_after_it_leaves_a_camera_snapshot():
    module = configured_module()
    module.update_inference_status(inference_status([detection(3)]))
    module.update_inference_status(inference_status([]))

    result = module.update_inference_status(inference_status([detection(3)]))

    assert [row["detection_id"] for row in result["live_detections"]] == [2, 1]


def test_unavailable_module_reports_feed_error_without_detections():
    module = DecisionModule.unavailable()

    result = module.update_inference_status(inference_status([detection(1)]))

    assert result["live_detections"] == []
    assert result["decision_feed_available"] is False
    assert result["decision_feed_error"] == DecisionModule.UNAVAILABLE_MESSAGE