CREATE OR REPLACE VIEW metrics_minute AS SELECT
  sensor_id,
  date_trunc('minute', ts::timestamp)            AS minute,
  round(avg(pm2_5)::numeric, 2)       AS pm2_5_moyen,
  round(max(pm2_5)::numeric, 2)       AS pm2_5_max,
  count(*)                            AS nb_mesures,
  count(*) FILTER (WHERE is_anomaly)  AS nb_anomalies
FROM measurements
GROUP BY sensor_id, date_trunc('minute', ts::timestamp);

