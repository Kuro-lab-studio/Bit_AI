-- Add anonymous, tab-scoped sessions to the existing D1 chat schema.
-- Token values are never stored; only SHA-256 hashes are persisted.
CREATE TABLE IF NOT EXISTS guest_sessions (
  token_hash TEXT PRIMARY KEY,
  user_id TEXT NOT NULL UNIQUE,
  created_at INTEGER NOT NULL,
  last_seen_at INTEGER NOT NULL,
  expires_at INTEGER NOT NULL,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_guest_sessions_expires
  ON guest_sessions(expires_at);

CREATE INDEX IF NOT EXISTS idx_guest_sessions_user
  ON guest_sessions(user_id);
