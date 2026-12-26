CREATE TABLE IF NOT EXISTS mesurements (
  sensor_id TEXT  NOT NULL,
  ts              TEXT NOT NULL,
  pm2_5           DOUBLE PRECESION NOT NULL,
  is_anomlay      BOOLEAN NOT NULL,
  injected        BOOLEAN,
  PRIMARY KEY (sensor_id, ts)
);
