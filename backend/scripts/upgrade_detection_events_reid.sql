BEGIN;

ALTER TABLE detection_events
    ADD COLUMN IF NOT EXISTS source_event_id UUID,
    ADD COLUMN IF NOT EXISTS source_revision INTEGER NOT NULL DEFAULT 1,
    ADD COLUMN IF NOT EXISTS passage_id UUID,
    ADD COLUMN IF NOT EXISTS road_end TEXT,
    ADD COLUMN IF NOT EXISTS yolo_class_id INTEGER,
    ADD COLUMN IF NOT EXISTS yolo_class_name TEXT;

UPDATE detection_events
SET source_event_id = gen_random_uuid()
WHERE source_event_id IS NULL;

ALTER TABLE detection_events
    ALTER COLUMN source_event_id SET DEFAULT gen_random_uuid(),
    ALTER COLUMN source_event_id SET NOT NULL;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'ck_detection_source_revision'
          AND conrelid = 'detection_events'::regclass
    ) THEN
        ALTER TABLE detection_events
            ADD CONSTRAINT ck_detection_source_revision
            CHECK (source_revision >= 1);
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'ck_detection_yolo_class_pair'
          AND conrelid = 'detection_events'::regclass
    ) THEN
        ALTER TABLE detection_events
            ADD CONSTRAINT ck_detection_yolo_class_pair
            CHECK (
                (yolo_class_id IS NULL AND yolo_class_name IS NULL)
                OR (
                    yolo_class_id IS NOT NULL
                    AND yolo_class_id >= 0
                    AND yolo_class_name IS NOT NULL
                )
            );
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'ck_detection_road_end'
          AND conrelid = 'detection_events'::regclass
    ) THEN
        ALTER TABLE detection_events
            ADD CONSTRAINT ck_detection_road_end
            CHECK (road_end IS NULL OR road_end IN ('north', 'south'));
    END IF;
END
$$;

CREATE UNIQUE INDEX IF NOT EXISTS uq_detection_source_event_id
    ON detection_events (source_event_id);
CREATE INDEX IF NOT EXISTS idx_detection_passage
    ON detection_events (passage_id);

COMMENT ON COLUMN detection_events.track_id IS
    'Camera-local tracker ID; source_event_id is the durable event idempotency key.';
COMMENT ON COLUMN detection_events.passage_id IS
    'Shared UUID linking North/South observations of one matched vehicle passage.';
COMMENT ON COLUMN detection_events.road_end IS
    'Effective North/South camera slot when the vehicle track was observed.';
COMMENT ON COLUMN detection_events.yolo_class_id IS
    'Confidence-weighted YOLO class ID, distinct from the normalized vehicle_classes foreign key.';

COMMIT;
