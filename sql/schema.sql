CREATE TABLE IF NOT EXISTS measurements (
  sensor_id   TEXT                     NOT NULL,
  ts          TIMESTAMPTZ              NOT NULL,
  pm2_5       DOUBLE PRECISION         NOT NULL,
  is_anomaly  BOOLEAN                  NOT NULL,
  injected    BOOLEAN,
  PRIMARY KEY (sensor_id, ts)
);

CREATE TABLE IF NOT EXISTS metrics_daily (
  day            DATE             NOT NULL,
  sensor_id      TEXT             NOT NULL,
  pm2_5_moyen    DOUBLE PRECISION NOT NULL,
  pm2_5_max      DOUBLE PRECISION NOT NULL,
  pm2_5_min      DOUBLE PRECISION NOT NULL,
  nb_mesures     INTEGER          NOT NULL,
  nb_anomalies   INTEGER          NOT NULL,
  taux_anomalie  DOUBLE PRECISION NOT NULL,
  updated_at     TIMESTAMPTZ      NOT NULL DEFAULT now(),
  PRIMARY KEY (day, sensor_id)
);
