BEGIN;

CREATE TABLE IF NOT EXISTS vehicle_waits (
    wait_id       UUID      PRIMARY KEY DEFAULT gen_random_uuid(),
    camera_id     INTEGER   NOT NULL REFERENCES cameras (camera_id),
    track_id      INTEGER   NOT NULL,
    road_end      TEXT      NOT NULL CHECK (road_end IN ('north', 'south')),
    arrived_at    TIMESTAMP NOT NULL,
    granted_at    TIMESTAMP NOT NULL,
    wait_seconds  NUMERIC(10,3) NOT NULL CHECK (wait_seconds >= 0),
    CONSTRAINT ck_vehicle_wait_times CHECK (granted_at >= arrived_at)
);

CREATE INDEX IF NOT EXISTS idx_vehicle_waits_arrived
    ON vehicle_waits (arrived_at, road_end);

COMMENT ON TABLE vehicle_waits IS
    'Completed per-track intervals from first live detection to right-of-way grant.';

COMMIT;
