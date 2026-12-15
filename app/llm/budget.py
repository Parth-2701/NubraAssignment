from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import GLOBAL_HARD_CAP_USD, ModelConfig
from app.errors import BudgetExceededError

NANOS_PER_USD = 1_000_000_000
INPUT_SAFETY_FACTOR = 1.20

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ledger_calls (
    call_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    step TEXT NOT NULL,
    created_at TEXT NOT NULL,
    settled_at TEXT,
    provider TEXT NOT NULL,
    configured_model_id TEXT NOT NULL,
    returned_model_id TEXT NOT NULL,
    estimated_input_tokens INTEGER NOT NULL,
    estimated_output_tokens INTEGER NOT NULL,
    max_output_tokens INTEGER NOT NULL,
    reported_input_tokens INTEGER NOT NULL,
    reported_output_tokens INTEGER NOT NULL,
    price_input_per_m REAL NOT NULL,
    price_output_per_m REAL NOT NULL,
    reserved_nanos INTEGER NOT NULL,
    settled_nanos INTEGER NOT NULL,
    attempt INTEGER NOT NULL,
    status_code INTEGER,
    error_type TEXT NOT NULL,
    usage_provenance TEXT NOT NULL,
    reservation_status TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ledger_calls_status ON ledger_calls (reservation_status);
CREATE INDEX IF NOT EXISTS idx_ledger_calls_stage ON ledger_calls (stage, reservation_status);
CREATE INDEX IF NOT EXISTS idx_ledger_calls_model ON ledger_calls (configured_model_id, reservation_status);

CREATE TABLE IF NOT EXISTS ledger_resets (
    reset_id TEXT PRIMARY KEY,
    reset_at TEXT NOT NULL,
    previous_spent_nanos INTEGER NOT NULL,
    previous_calls INTEGER NOT NULL,
    reason TEXT NOT NULL
);
"""


def to_nanos(usd: float) -> int:
    return round(usd * NANOS_PER_USD)


def to_usd(nanos: int) -> float:
    return nanos / NANOS_PER_USD


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def estimate_worst_case_cost_usd(
    model: ModelConfig,
    estimated_input_tokens: int,
    max_output_tokens: int,
    safety_factor: float = INPUT_SAFETY_FACTOR,
) -> float:
    safe_input = int(estimated_input_tokens * safety_factor) + 1
    return model.cost_usd(safe_input, max_output_tokens)


@dataclass
class Reservation:
    amount_nanos: int
    call_id: str = ""
    open: bool = True

    @property
    def amount_usd(self) -> float:
        return to_usd(self.amount_nanos)


@dataclass
class CallRecord:
    step: str
    model_id: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int
    usage_provenance: str = "provider_reported"
    status: str = "settled"


class BudgetLedger:
    def __init__(
        self,
        total_budget_usd: float = GLOBAL_HARD_CAP_USD,
        path: Path | None = None,
        *,
        stage: str = "serve",
        stage_budget_usd: float | None = None,
        run_id: str | None = None,
    ):
        self.total_budget_usd = min(float(total_budget_usd), GLOBAL_HARD_CAP_USD)
        self.stage = stage
        self.stage_budget_usd = min(float(stage_budget_usd), self.total_budget_usd) if stage_budget_usd is not None else None
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.path = path
        self.json_path: Path | None = path if (path is not None and path.suffix.lower() == ".json") else None
        if path is None:
            self.db_path: Path | None = None
        elif path.suffix.lower() == ".json":
            self.db_path = path.with_suffix(".db")
        else:
            self.db_path = path

        self._lock = asyncio.Lock()
        self._thread_lock = threading.Lock()
        self._conn = self._open_connection()
        self._init_db()

    def _open_connection(self) -> sqlite3.Connection:
        if self.db_path is None:
            conn = sqlite3.connect(":memory:", timeout=30.0, isolation_level=None, check_same_thread=False)
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=30000;")
        return conn

    def _init_db(self) -> None:
        with self._thread_lock:
            self._conn.executescript(SCHEMA_SQL)
            if self.json_path is not None and self.json_path.exists():
                count = self._conn.execute("SELECT COUNT(*) FROM ledger_calls").fetchone()[0]
                if count == 0:
                    data = json.loads(self.json_path.read_text(encoding="utf-8"))
                    legacy_spent = to_nanos(float(data.get("spent_usd", 0.0)))
                    legacy_in = int(data.get("input_tokens", 0))
                    legacy_out = int(data.get("output_tokens", 0))
                    legacy_calls = int(data.get("calls", 0))
                    if legacy_spent > 0 or legacy_calls > 0:
                        self._conn.execute(
                            """
                            INSERT INTO ledger_calls (
                                call_id, request_id, run_id, stage, step, created_at, settled_at,
                                provider, configured_model_id, returned_model_id,
                                estimated_input_tokens, estimated_output_tokens, max_output_tokens,
                                reported_input_tokens, reported_output_tokens,
                                price_input_per_m, price_output_per_m,
                                reserved_nanos, settled_nanos, attempt, status_code, error_type,
                                usage_provenance, reservation_status
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                f"legacy-{uuid.uuid4().hex[:8]}", "legacy", self.run_id, self.stage, "legacy",
                                utc_now_iso(), utc_now_iso(), "legacy", "legacy", "legacy",
                                legacy_in, legacy_out, legacy_out, legacy_in, legacy_out,
                                0.0, 0.0, legacy_spent, legacy_spent, max(1, legacy_calls), 200, "",
                                "provider_reported", "settled",
                            ),
                        )

    def close(self) -> None:
        with self._thread_lock:
            self._conn.close()

    def _aggregate(self) -> tuple[int, int, int, int, int]:
        with self._thread_lock:
            row = self._conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN reservation_status IN ('settled', 'ambiguous') THEN settled_nanos ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN reservation_status = 'reserved' THEN reserved_nanos ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN reservation_status IN ('settled', 'ambiguous') THEN reported_input_tokens ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN reservation_status IN ('settled', 'ambiguous') THEN reported_output_tokens ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN reservation_status IN ('settled', 'ambiguous') THEN CASE WHEN step = 'legacy' THEN attempt ELSE 1 END ELSE 0 END), 0)
                FROM ledger_calls
                """
            ).fetchone()
        return int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(row[4])

    def stage_usage_nanos(self, stage: str | None = None) -> tuple[int, int]:
        target = stage or self.stage
        with self._thread_lock:
            row = self._conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN reservation_status IN ('settled', 'ambiguous') THEN settled_nanos ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN reservation_status = 'reserved' THEN reserved_nanos ELSE 0 END), 0)
                FROM ledger_calls
                WHERE stage = ?
                """,
                (target,),
            ).fetchone()
        return int(row[0]), int(row[1])

    @property
    def spent_nanos(self) -> int:
        return self._aggregate()[0]

    @property
    def reserved_nanos(self) -> int:
        return self._aggregate()[1]

    @property
    def input_tokens(self) -> int:
        return self._aggregate()[2]

    @property
    def output_tokens(self) -> int:
        return self._aggregate()[3]

    @property
    def calls(self) -> int:
        return self._aggregate()[4]

    @property
    def spent_usd(self) -> float:
        return to_usd(self.spent_nanos)

    @property
    def reserved_usd(self) -> float:
        return to_usd(self.reserved_nanos)

    async def reserve(
        self,
        amount_usd: float,
        *,
        request_id: str = "",
        stage: str | None = None,
        step: str = "",
        provider: str = "",
        configured_model_id: str = "",
        estimated_input_tokens: int = 0,
        max_output_tokens: int = 0,
        price_input_per_m: float = 0.0,
        price_output_per_m: float = 0.0,
        attempt: int = 1,
    ) -> Reservation:
        amount_nanos = to_nanos(amount_usd)
        target_stage = stage or self.stage
        call_id = uuid.uuid4().hex
        async with self._lock:
            with self._thread_lock:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    spent_n, reserved_n = self._totals_locked()
                    cap_nanos = to_nanos(self.total_budget_usd)
                    if spent_n + reserved_n + amount_nanos > cap_nanos:
                        self._conn.execute("ROLLBACK")
                        raise BudgetExceededError(
                            f"total budget ${self.total_budget_usd:.4f} would be exceeded: "
                            f"spent ${to_usd(spent_n):.4f}, reserved ${to_usd(reserved_n):.4f}, "
                            f"this call needs up to ${amount_usd:.4f}",
                            scope="total",
                        )
                    if self.stage_budget_usd is not None:
                        s_spent, s_res = self._stage_totals_locked(target_stage)
                        if s_spent + s_res + amount_nanos > to_nanos(self.stage_budget_usd):
                            self._conn.execute("ROLLBACK")
                            raise BudgetExceededError(
                                f"{target_stage} allocation ${self.stage_budget_usd:.4f} would be exceeded: "
                                f"spent ${to_usd(s_spent):.4f}, reserved ${to_usd(s_res):.4f}, "
                                f"this call needs up to ${amount_usd:.4f}",
                                scope="stage",
                            )
                    self._conn.execute(
                        """
                        INSERT INTO ledger_calls (
                            call_id, request_id, run_id, stage, step, created_at, settled_at,
                            provider, configured_model_id, returned_model_id,
                            estimated_input_tokens, estimated_output_tokens, max_output_tokens,
                            reported_input_tokens, reported_output_tokens,
                            price_input_per_m, price_output_per_m,
                            reserved_nanos, settled_nanos, attempt, status_code, error_type,
                            usage_provenance, reservation_status
                        ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, '', ?, ?, ?, 0, 0, ?, ?, ?, 0, ?, NULL, '', 'reserved_max', 'reserved')
                        """,
                        (
                            call_id, request_id, self.run_id, target_stage, step, utc_now_iso(),
                            provider, configured_model_id,
                            estimated_input_tokens, max_output_tokens, max_output_tokens,
                            price_input_per_m, price_output_per_m,
                            amount_nanos, attempt,
                        ),
                    )
                    self._conn.execute("COMMIT")
                except BaseException:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise
            return Reservation(amount_nanos=amount_nanos, call_id=call_id)

    def _totals_locked(self) -> tuple[int, int]:
        row = self._conn.execute(
            """
            SELECT
                COALESCE(SUM(CASE WHEN reservation_status IN ('settled', 'ambiguous') THEN settled_nanos ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN reservation_status = 'reserved' THEN reserved_nanos ELSE 0 END), 0)
            FROM ledger_calls
            """
        ).fetchone()
        return int(row[0]), int(row[1])

    def _stage_totals_locked(self, stage: str) -> tuple[int, int]:
        row = self._conn.execute(
            """
            SELECT
                COALESCE(SUM(CASE WHEN reservation_status IN ('settled', 'ambiguous') THEN settled_nanos ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN reservation_status = 'reserved' THEN reserved_nanos ELSE 0 END), 0)
            FROM ledger_calls
            WHERE stage = ?
            """,
            (stage,),
        ).fetchone()
        return int(row[0]), int(row[1])

    async def settle(
        self,
        reservation: Reservation,
        cost_usd: float,
        input_tokens: int,
        output_tokens: int,
        *,
        returned_model_id: str = "",
        usage_provenance: str = "provider_reported",
        status_code: int | None = 200,
    ) -> None:
        async with self._lock:
            if not reservation.open:
                return
            reservation.open = False
            settled_nanos = to_nanos(cost_usd)
            with self._thread_lock:
                self._conn.execute("BEGIN IMMEDIATE")
                self._conn.execute(
                    """
                    UPDATE ledger_calls
                    SET settled_at = ?, returned_model_id = ?,
                        reported_input_tokens = ?, reported_output_tokens = ?,
                        settled_nanos = ?, status_code = ?,
                        usage_provenance = ?, reservation_status = 'settled'
                    WHERE call_id = ? AND reservation_status = 'reserved'
                    """,
                    (
                        utc_now_iso(), returned_model_id,
                        input_tokens, output_tokens,
                        settled_nanos, status_code,
                        usage_provenance, reservation.call_id,
                    ),
                )
                self._conn.execute("COMMIT")
            self._save_json_snapshot()

    async def ambiguous_settle(
        self,
        reservation: Reservation,
        *,
        estimated_input_tokens: int,
        max_output_tokens: int,
        error_type: str = "timeout",
        status_code: int | None = 504,
    ) -> int:
        async with self._lock:
            if not reservation.open:
                return 0
            reservation.open = False
            with self._thread_lock:
                self._conn.execute("BEGIN IMMEDIATE")
                self._conn.execute(
                    """
                    UPDATE ledger_calls
                    SET settled_at = ?,
                        reported_input_tokens = ?, reported_output_tokens = ?,
                        settled_nanos = reserved_nanos, status_code = ?,
                        error_type = ?, usage_provenance = 'reserved_max',
                        reservation_status = 'ambiguous'
                    WHERE call_id = ? AND reservation_status = 'reserved'
                    """,
                    (
                        utc_now_iso(),
                        estimated_input_tokens, max_output_tokens,
                        status_code, error_type, reservation.call_id,
                    ),
                )
                self._conn.execute("COMMIT")
            self._save_json_snapshot()
            return reservation.amount_nanos

    async def release(
        self,
        reservation: Reservation,
        *,
        error_type: str = "",
        status_code: int | None = None,
    ) -> None:
        async with self._lock:
            if not reservation.open:
                return
            reservation.open = False
            with self._thread_lock:
                self._conn.execute("BEGIN IMMEDIATE")
                self._conn.execute(
                    """
                    UPDATE ledger_calls
                    SET settled_at = ?, settled_nanos = 0,
                        status_code = ?, error_type = ?,
                        reservation_status = 'released'
                    WHERE call_id = ? AND reservation_status = 'reserved'
                    """,
                    (utc_now_iso(), status_code, error_type, reservation.call_id),
                )
                self._conn.execute("COMMIT")
            self._save_json_snapshot()

    def by_stage(self) -> dict[str, dict[str, float | int]]:
        with self._thread_lock:
            rows = self._conn.execute(
                """
                SELECT stage,
                       COALESCE(SUM(CASE WHEN reservation_status IN ('settled', 'ambiguous') THEN settled_nanos ELSE 0 END), 0),
                       COALESCE(SUM(CASE WHEN reservation_status = 'reserved' THEN reserved_nanos ELSE 0 END), 0),
                       COUNT(*)
                FROM ledger_calls
                WHERE reservation_status IN ('settled', 'ambiguous', 'reserved')
                GROUP BY stage
                """
            ).fetchall()
        return {
            stage: {"spent_usd": to_usd(int(s)), "reserved_usd": to_usd(int(r)), "calls": int(c)}
            for stage, s, r, c in rows
        }

    def by_model(self) -> dict[str, dict[str, float | int]]:
        with self._thread_lock:
            rows = self._conn.execute(
                """
                SELECT configured_model_id,
                       COALESCE(SUM(settled_nanos), 0),
                       COALESCE(SUM(reported_input_tokens), 0),
                       COALESCE(SUM(reported_output_tokens), 0),
                       COUNT(*)
                FROM ledger_calls
                WHERE reservation_status IN ('settled', 'ambiguous') AND configured_model_id != ''
                GROUP BY configured_model_id
                """
            ).fetchall()
        return {
            mid: {
                "spent_usd": to_usd(int(s)),
                "input_tokens": int(tin),
                "output_tokens": int(tout),
                "calls": int(c),
            }
            for mid, s, tin, tout, c in rows
        }

    def snapshot(self) -> dict[str, Any]:
        spent_n, reserved_n, in_tok, out_tok, calls = self._aggregate()
        spent_u = to_usd(spent_n)
        reserved_u = to_usd(reserved_n)
        return {
            "total_budget_usd": self.total_budget_usd,
            "global_hard_cap_usd": GLOBAL_HARD_CAP_USD,
            "spent_usd": spent_u,
            "reserved_usd": reserved_u,
            "remaining_usd": max(0.0, self.total_budget_usd - spent_u - reserved_u),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "calls": calls,
            "by_stage": self.by_stage(),
            "by_model": self.by_model(),
        }

    def reset(self, *, confirm: bool, reason: str = "manual_reset") -> None:
        if not confirm:
            raise ValueError("budget reset requires confirm=True")
        with self._thread_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            spent_n, _, _, _, calls = self._aggregate_locked()
            self._conn.execute(
                "INSERT INTO ledger_resets (reset_id, reset_at, previous_spent_nanos, previous_calls, reason) VALUES (?, ?, ?, ?, ?)",
                (uuid.uuid4().hex, utc_now_iso(), spent_n, calls, reason),
            )
            self._conn.execute("DELETE FROM ledger_calls")
            self._conn.execute("COMMIT")
        self._save_json_snapshot()

    def _aggregate_locked(self) -> tuple[int, int, int, int, int]:
        row = self._conn.execute(
            """
            SELECT
                COALESCE(SUM(CASE WHEN reservation_status IN ('settled', 'ambiguous') THEN settled_nanos ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN reservation_status = 'reserved' THEN reserved_nanos ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN reservation_status IN ('settled', 'ambiguous') THEN reported_input_tokens ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN reservation_status IN ('settled', 'ambiguous') THEN reported_output_tokens ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN reservation_status IN ('settled', 'ambiguous') THEN 1 ELSE 0 END), 0)
            FROM ledger_calls
            """
        ).fetchone()
        return int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(row[4])

    def _save_json_snapshot(self) -> None:
        if self.json_path is None:
            return
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        spent_n, _, in_tok, out_tok, calls = self._aggregate()
        data = {
            "spent_usd": to_usd(spent_n),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "calls": calls,
        }
        tmp_path = self.json_path.with_name(self.json_path.name + ".tmp")
        tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.json_path)


class RequestBudget:
    def __init__(
        self,
        cap_usd: float,
        ledger: BudgetLedger,
        *,
        request_id: str | None = None,
        stage: str | None = None,
    ):
        self.cap_usd = cap_usd
        self.ledger = ledger
        self.request_id = request_id or uuid.uuid4().hex[:12]
        self.stage = stage or ledger.stage
        self.spent_nanos = 0
        self.reserved_nanos = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls: list[CallRecord] = []
        self.ambiguous_calls: list[CallRecord] = []
        self._lock = asyncio.Lock()

    @property
    def spent_usd(self) -> float:
        return to_usd(self.spent_nanos)

    @property
    def reserved_usd(self) -> float:
        return to_usd(self.reserved_nanos)

    @property
    def remaining_usd(self) -> float:
        return max(0.0, to_usd(to_nanos(self.cap_usd) - self.spent_nanos - self.reserved_nanos))

    async def reserve(
        self,
        amount_usd: float,
        *,
        step: str = "",
        provider: str = "",
        configured_model_id: str = "",
        estimated_input_tokens: int = 0,
        max_output_tokens: int = 0,
        price_input_per_m: float = 0.0,
        price_output_per_m: float = 0.0,
        attempt: int = 1,
    ) -> Reservation:
        async with self._lock:
            if self.spent_nanos + self.reserved_nanos + to_nanos(amount_usd) > to_nanos(self.cap_usd):
                raise BudgetExceededError(
                    f"request cap ${self.cap_usd:.4f} would be exceeded: "
                    f"spent ${self.spent_usd:.4f}, reserved ${self.reserved_usd:.4f}, "
                    f"this call needs up to ${amount_usd:.4f}",
                    scope="request",
                )
            reservation = await self.ledger.reserve(
                amount_usd,
                request_id=self.request_id,
                stage=self.stage,
                step=step,
                provider=provider,
                configured_model_id=configured_model_id,
                estimated_input_tokens=estimated_input_tokens,
                max_output_tokens=max_output_tokens,
                price_input_per_m=price_input_per_m,
                price_output_per_m=price_output_per_m,
                attempt=attempt,
            )
            self.reserved_nanos += reservation.amount_nanos
            return reservation

    async def settle(
        self,
        reservation: Reservation,
        *,
        step: str,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        latency_ms: int,
        returned_model_id: str = "",
        usage_provenance: str = "provider_reported",
        status_code: int | None = 200,
    ) -> None:
        async with self._lock:
            if not reservation.open:
                return
            await self.ledger.settle(
                reservation,
                cost_usd,
                input_tokens,
                output_tokens,
                returned_model_id=returned_model_id,
                usage_provenance=usage_provenance,
                status_code=status_code,
            )
            self.reserved_nanos -= reservation.amount_nanos
            self.spent_nanos += to_nanos(cost_usd)
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.calls.append(
                CallRecord(
                    step, model_id, input_tokens, output_tokens, cost_usd, latency_ms,
                    usage_provenance=usage_provenance, status="settled",
                )
            )

    async def ambiguous_settle(
        self,
        reservation: Reservation,
        *,
        step: str,
        model_id: str,
        estimated_input_tokens: int,
        max_output_tokens: int,
        latency_ms: int,
        error_type: str = "timeout",
        status_code: int | None = 504,
    ) -> None:
        async with self._lock:
            if not reservation.open:
                return
            charged_nanos = await self.ledger.ambiguous_settle(
                reservation,
                estimated_input_tokens=estimated_input_tokens,
                max_output_tokens=max_output_tokens,
                error_type=error_type,
                status_code=status_code,
            )
            self.reserved_nanos -= reservation.amount_nanos
            self.spent_nanos += charged_nanos
            self.input_tokens += estimated_input_tokens
            self.output_tokens += max_output_tokens
            self.ambiguous_calls.append(
                CallRecord(
                    step, model_id, estimated_input_tokens, max_output_tokens, to_usd(charged_nanos), latency_ms,
                    usage_provenance="reserved_max", status="ambiguous",
                )
            )

    async def release(
        self,
        reservation: Reservation,
        *,
        error_type: str = "",
        status_code: int | None = None,
    ) -> None:
        async with self._lock:
            if not reservation.open:
                return
            await self.ledger.release(reservation, error_type=error_type, status_code=status_code)
            self.reserved_nanos -= reservation.amount_nanos

    def usage(self) -> dict[str, object]:
        return {
            "cost_usd": self.spent_usd,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "calls": [
                {
                    "step": c.step,
                    "model_id": c.model_id,
                    "input_tokens": c.input_tokens,
                    "output_tokens": c.output_tokens,
                    "cost_usd": c.cost_usd,
                    "latency_ms": c.latency_ms,
                }
                for c in self.calls
            ],
        }


def reset_cli(argv: list[str] | None = None) -> int:
    from app.config import get_settings

    settings = get_settings()
    p = argparse.ArgumentParser(prog="budget-reset", description="Explicitly reset the persistent spend ledger.")
    p.add_argument("--ledger", type=Path, default=settings.ledger_path)
    p.add_argument("--reason", type=str, default="manual_experiment_reset")
    p.add_argument("--confirm", action="store_true", help="Required confirmation flag to reset spend ledger")
    args = p.parse_args(argv)
    if not args.confirm:
        print("refusing to reset ledger without --confirm")
        return 2
    ledger = BudgetLedger(settings.total_budget_usd, args.ledger)
    try:
        before = ledger.spent_usd
        ledger.reset(confirm=True, reason=args.reason)
        print(f"reset ledger {args.ledger} (previous spend ${before:.6f}; reason={args.reason})")
    finally:
        ledger.close()
    return 0


if __name__ == "__main__":
    sys.exit(reset_cli())