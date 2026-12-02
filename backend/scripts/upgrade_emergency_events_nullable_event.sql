-- Manual emergency triggers have no detection event, so event_id must be
-- nullable. Automatic (detection-driven) emergencies will still set it.
BEGIN;

ALTER TABLE emergency_events ALTER COLUMN event_id DROP NOT NULL;

COMMIT;
