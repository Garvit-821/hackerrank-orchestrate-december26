import sqlite3
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


class DataStore:
    """Read-only SQLite and campaign-brief data layer enforcing `as_of` cutoff queries."""

    def __init__(self, dataset_dir: str = "dataset"):
        self.dataset_dir = Path(dataset_dir)
        self._conns: Dict[str, sqlite3.Connection] = {}
        self._briefs_by_campaign: Dict[str, Dict[str, str]] = {}
        self._load_briefs()

    def _conn(self, db_name: str) -> sqlite3.Connection:
        if db_name not in self._conns:
            db_path = self.dataset_dir / f"{db_name}.sqlite"
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            self._conns[db_name] = conn
        return self._conns[db_name]

    def close(self) -> None:
        for conn in self._conns.values():
            conn.close()
        self._conns.clear()

    def _load_briefs(self) -> None:
        briefs_dir = self.dataset_dir / "campaign_briefs"
        if not briefs_dir.exists():
            return
        for md_file in sorted(briefs_dir.glob("*.md")):
            text = md_file.read_text(encoding="utf-8")
            cid = None
            for line in text.splitlines():
                if "Campaign ID" in line and "`" in line:
                    parts = line.split("`")
                    if len(parts) >= 2:
                        cid = parts[1].strip()
                        break
            if cid:
                self._briefs_by_campaign[cid] = {
                    "campaign_id": cid,
                    "file": md_file.name,
                    "content": text,
                }

    def get_campaign_brief(self, campaign_id: str) -> Optional[Dict[str, str]]:
        return self._briefs_by_campaign.get(campaign_id)

    def get_case_scopes(self, case_id: str) -> List[Dict[str, Any]]:
        rows = self._conn("case_scopes").execute(
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_deliveries_for_scope(self, scope_id: str, as_of: str) -> List[Dict[str, Any]]:
        rows = self._conn("delivery_report").execute(
            "SELECT * FROM delivery_report WHERE scope_id = ? AND delivery_date <= ? ORDER BY delivery_date, delivery_id",
            (scope_id, as_of),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_delivery_by_id(self, delivery_id: str) -> Optional[Dict[str, Any]]:
        row = self._conn("delivery_report").execute(
            "SELECT * FROM delivery_report WHERE delivery_id = ?",
            (delivery_id,),
        ).fetchone()
        return dict(row) if row else None

    def get_outcome_reports(
        self, delivery_id: str, event: str, as_of: str
    ) -> List[Dict[str, Any]]:
        rows = self._conn("outcome_reports").execute(
            """
            SELECT * FROM outcome_reports
            WHERE delivery_id = ? AND event = ? AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            """,
            (delivery_id, event, as_of),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_secondary_reports(
        self, delivery_id: str, metric: str, as_of: str
    ) -> List[Dict[str, Any]]:
        rows = self._conn("secondary_reports").execute(
            """
            SELECT * FROM secondary_reports
            WHERE delivery_id = ? AND metric = ? AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            """,
            (delivery_id, metric, as_of),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_ad_limit(
        self, scope_id: str, ad_id: str, as_of: str
    ) -> Optional[Dict[str, Any]]:
        row = self._conn("ad_limits").execute(
            """
            SELECT * FROM ad_limits
            WHERE scope_id = ? AND ad_id = ? AND effective_on <= ? AND reported_on <= ?
            ORDER BY effective_on DESC, reported_on DESC, limit_id DESC
            LIMIT 1
            """,
            (scope_id, ad_id, as_of, as_of),
        ).fetchone()
        return dict(row) if row else None

    def get_ab_tests_for_deliveries(
        self, delivery_ids: List[str], as_of: str
    ) -> List[Dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        rows = self._conn("ab_tests").execute(
            f"""
            SELECT * FROM ab_tests
            WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
            ORDER BY comparison_id, arm_id, delivery_id
            """,
            (*delivery_ids, as_of),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_video_segments(self, delivery_id: str, as_of: str) -> List[Dict[str, Any]]:
        rows = self._conn("video_segment_metrics").execute(
            """
            SELECT * FROM video_segment_metrics
            WHERE delivery_id = ? AND reported_on <= ?
            ORDER BY segment_start_ms ASC
            """,
            (delivery_id, as_of),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_ad(self, ad_id: str) -> Optional[Dict[str, Any]]:
        row = self._conn("ads").execute(
            "SELECT * FROM ads WHERE ad_id = ?",
            (ad_id,),
        ).fetchone()
        return dict(row) if row else None

    def get_peer_ads(self, campaign_id: str) -> List[Dict[str, Any]]:
        rows = self._conn("ads").execute(
            "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = 'peer' ORDER BY ad_id",
            (campaign_id,),
        ).fetchall()
        return [dict(r) for r in rows]

