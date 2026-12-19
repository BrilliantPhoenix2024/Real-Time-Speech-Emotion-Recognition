"""Verify the archives, audit original recordings and write separate manifests."""

from ser.data.manifest import audit

if __name__ == "__main__":
    raise SystemExit(0 if audit() else 1)
