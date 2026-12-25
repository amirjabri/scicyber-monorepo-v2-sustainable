"""Lightweight FastAPI server for the 5-crisis confederacy web frontend."""

from __future__ import annotations

import importlib
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

try:  # pragma: no cover - exercised only when fastapi is installed
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel

    HAS_FASTAPI = True
except ImportError:  # pragma: no cover - pure-stdlib environments
    HAS_FASTAPI = False
    FastAPI = object  # type: ignore[assignment,misc]
    HTTPException = Exception  # type: ignore[assignment,misc]
    HTMLResponse = object  # type: ignore[assignment,misc]
    BaseModel = object  # type: ignore[assignment,misc]

from confederacy_sim.cassette import SessionCassette
from confederacy_sim.crisis_mapper import (
    global_gauges,
    mechanism_gauge_table,
    regional_gauges,
)
from confederacy_sim.graph_mapper import to_cybernetic_graph
from confederacy_sim.simulation import (
    ConfederacyAction,
    ConfederacySimulator,
    ConfederacyState,
)

APP_DIR = Path(__file__).resolve().parent
WEB_INDEX = APP_DIR / "web" / "index.html"

if HAS_FASTAPI:

    class NewSessionRequest(BaseModel):
        session_id: str | None = None
        n_actors: int = 7
        n_commons: int = 2
        disabled_mechanisms: list[str] = []

    class ActionRequest(BaseModel):
        session_id: str
        kind: str = "none"
        target_actor_idx: int = 0
        target_commons_idx: int = 0
        magnitude: float = 0.0

    class StepRequest(BaseModel):
        session_id: str
        steps: int = 1

else:  # pragma: no cover

    class NewSessionRequest:  # type: ignore[no-redef]
        pass

    class ActionRequest:  # type: ignore[no-redef]
        pass

    class StepRequest:  # type: ignore[no-redef]
        pass


class SessionStore:
    """In-memory session registry with cassette logging and optional advisory hook."""

    def __init__(self, cassette: SessionCassette | None = None) -> None:
        self.cassette = cassette or SessionCassette()
        self.sessions: dict[str, tuple[ConfederacySimulator, ConfederacyState]] = {}
        self.hook: Callable[[Any], dict[str, Any]] | None = None

    def new_session(
        self,
        *,
        session_id: str,
        n_actors: int = 7,
        n_commons: int = 2,
        disabled_mechanisms: list[str] | None = None,
    ) -> dict[str, Any]:
        simulator = ConfederacySimulator(
            n_actors=n_actors,
            n_commons=n_commons,
            disabled=tuple(disabled_mechanisms or ()),
        )
        state = simulator.initial_state()
        self.sessions[session_id] = (simulator, state)
        self._record(session_id, state, event="new")
        return self.describe(session_id)

    def describe(self, session_id: str) -> dict[str, Any]:
        _simulator, state = self._get(session_id)
        regional = regional_gauges(state)
        snapshot = to_cybernetic_graph(state)
        payload: dict[str, Any] = {
            "session_id": session_id,
            "summary": state.summary(),
            "gauges": {"global": global_gauges(regional), "regions": regional},
            "graph_digest": snapshot.canonical_digest(),
            "active_mechanisms": list(state.active_mechanisms),
            "disabled_mechanisms": list(state.disabled_mechanisms),
            "mechanisms": mechanism_gauge_table(),
        }
        if self.hook is not None:
            payload["advisory"] = self.hook(snapshot)
        return payload

    def apply_action(
        self,
        session_id: str,
        *,
        kind: str = "none",
        target_actor_idx: int = 0,
        target_commons_idx: int = 0,
        magnitude: float = 0.0,
    ) -> dict[str, Any]:
        simulator, state = self._get(session_id)
        action = ConfederacyAction(
            kind=kind,
            target_actor_idx=int(target_actor_idx),
            target_commons_idx=int(target_commons_idx),
            magnitude=float(magnitude),
        )
        next_state = simulator.step(state, action)
        self.sessions[session_id] = (simulator, next_state)
        self._record(session_id, next_state, event="action", action=asdict(action))
        return self.describe(session_id)

    def step(self, session_id: str, steps: int = 1) -> dict[str, Any]:
        simulator, state = self._get(session_id)
        for _ in range(max(1, int(steps))):
            state = simulator.step(state)
        self.sessions[session_id] = (simulator, state)
        self._record(session_id, state, event="step")
        return self.describe(session_id)

    def _get(self, session_id: str) -> tuple[ConfederacySimulator, ConfederacyState]:
        if session_id not in self.sessions:
            raise KeyError(f"unknown session: {session_id}")
        return self.sessions[session_id]

    def _record(
        self,
        session_id: str,
        state: ConfederacyState,
        *,
        event: str,
        action: dict[str, Any] | None = None,
    ) -> None:
        self.cassette.record(
            {
                "session_id": session_id,
                "event": event,
                "epoch": state.epoch,
                "year": state.year,
                "summary": state.summary(),
                "action": action or {},
                "disabled_mechanisms": list(state.disabled_mechanisms),
                "graph_digest": to_cybernetic_graph(state).canonical_digest(),
            }
        )


def create_app(store: SessionStore | None = None) -> Any:
    """Build the FastAPI app (FastAPI must be installed)."""
    if not HAS_FASTAPI:
        raise RuntimeError("fastapi is not installed in this interpreter")
    app = FastAPI(title="Confederacy Sim — 5 Crisis Map", version="0.1.0")
    registry = store or SessionStore()

    @app.get("/", response_class=HTMLResponse)
    def index() -> Any:  # pragma: no cover - thin client
        return HTMLResponse(WEB_INDEX.read_text(encoding="utf-8"))

    @app.post("/api/new")
    def api_new(request: NewSessionRequest) -> dict[str, Any]:
        session_id = request.session_id or f"session-{len(registry.sessions) + 1}"
        return registry.new_session(
            session_id=session_id,
            n_actors=request.n_actors,
            n_commons=request.n_commons,
            disabled_mechanisms=list(request.disabled_mechanisms),
        )

    @app.post("/api/action")
    def api_action(request: ActionRequest) -> dict[str, Any]:
        try:
            return registry.apply_action(
                request.session_id,
                kind=request.kind,
                target_actor_idx=request.target_actor_idx,
                target_commons_idx=request.target_commons_idx,
                magnitude=request.magnitude,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/step")
    def api_step(request: StepRequest) -> dict[str, Any]:
        try:
            return registry.step(request.session_id, steps=request.steps)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/cassette")
    def api_cassette(session_id: str | None = None) -> dict[str, Any]:
        rows = registry.cassette.read_all()
        if session_id is not None:
            rows = [row for row in rows if row.get("session_id") == session_id]
        return {"records": rows, "count": len(rows)}

    app.state.session_store = registry
    return app


def _try_load_advisory(spec: str) -> Callable[[Any], dict[str, Any]] | None:
    """Resolve an optional ``module:factory`` advisory hook (e.g. a graph-JEPA adapter)."""
    if ":" not in spec:
        return None
    module_name, factory_name = spec.split(":", 1)
    try:
        module = importlib.import_module(module_name)
        factory = getattr(module, factory_name)
        return factory()
    except Exception:  # noqa: BLE001 - optional dependency, never fatal
        return None


def load_app() -> Any:  # pragma: no cover - uvicorn entry point
    app = create_app()
    spec = os.environ.get("CONFEDERACY_JEPA_ADVISORY", "")
    if spec:
        app.state.session_store.hook = _try_load_advisory(spec)
    return app


__all__ = [
    "HAS_FASTAPI",
    "SessionStore",
    "create_app",
    "load_app",
]
