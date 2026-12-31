CREATE TABLE IF NOT EXISTS catalog_assets (
  asset_name   TEXT        PRIMARY KEY,
  asset_type   TEXT        NOT NULL, -- kafka_topic | table | view | model | api
  description  TEXT        NOT NULL,
  owner        TEXT        NOT NULL DEFAULT 'dataops-team',
  schema_info  TEXT,
  updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS catalog_lineage (
  source_asset    TEXT        NOT NULL,
  target_asset    TEXT        NOT NULL,
  transformation  TEXT        NOT NULL,
  updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (source_asset, target_asset)
);

CREATE TABLE IF NOT EXISTS catalog_quality (
  asset_name         TEXT             PRIMARY KEY,
  row_count          BIGINT           NOT NULL,
  completeness_pct   DOUBLE PRECISION NOT NULL,
  freshness_seconds  DOUBLE PRECISION,
  checked_at         TIMESTAMPTZ      NOT NULL DEFAULT now()
);
