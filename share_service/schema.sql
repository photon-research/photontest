-- One row per shared page. `body` is the page data the user saw before upload (JSON). A deleted page keeps only
-- its id, kind and times, so the hourly create limit still counts it. `ip_hour` is a salted hash of the sender's
-- IP and the hour: it counts creates per hour and cannot link one hour to the next.
CREATE TABLE IF NOT EXISTS shares (
  id TEXT PRIMARY KEY,
  token_hash TEXT NOT NULL,
  ip_hour TEXT NOT NULL,
  kind TEXT NOT NULL,
  public INTEGER NOT NULL,
  deleted INTEGER NOT NULL DEFAULT 0,
  title TEXT NOT NULL,
  created TEXT NOT NULL,
  updated TEXT NOT NULL,
  size INTEGER NOT NULL,
  body TEXT NOT NULL,
  card BLOB
);
CREATE INDEX IF NOT EXISTS shares_ip_hour ON shares(ip_hour);
