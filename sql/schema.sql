CREATE TABLE IF NOT EXISTS measurements (
  sensor_id TEXT  NOT NULL,
  ts              TEXT NOT NULL,
  pm2_5           DOUBLE PRECISION NOT NULL,
  is_anomaly      BOOLEAN NOT NULL,
  injected        BOOLEAN,
  PRIMARY KEY (sensor_id, ts)
);
