"""Read-only catalog for trusted-local registered Python strategies."""
import os

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/api/python-strategies", tags=["python-strategies"])
_discovery_complete = False


def _discover_once() -> dict:
    global _discovery_complete
    from photontest import discover_python_strategies, python_strategy_load_errors

    if _discovery_complete:
        return {"load_errors": python_strategy_load_errors()}
    modules = tuple(
        item.strip()
        for item in os.environ.get("PHOTONTEST_TRUSTED_STRATEGY_MODULES", "").split(",")
        if item.strip()
    )
    roots = tuple(
        item.strip()
        for item in os.environ.get("PHOTONTEST_TRUSTED_PROJECT_ROOTS", "").split(os.pathsep)
        if item.strip()
    )
    result = discover_python_strategies(
        project_modules=modules,
        allowed_project_roots=roots,
    )
    _discovery_complete = True
    return result


@router.get("")
async def catalog() -> dict:
    try:
        from photontest import list_python_strategies

        discovery = _discover_once()

        return {
            "execution_boundary": "trusted_local_unsandboxed",
            "trust_warning": {
                "warning_id": "python-strategies.trusted-unsandboxed.v1",
                "message": "Installed and configured project strategies execute as trusted unsandboxed Python.",
                "display_policy": "once_per_project_environment",
            },
            "remote_source_execution": "unsupported",
            "live_support": "unsupported_until_separately_certified",
            "strategies": list_python_strategies(include_discovery=True),
            "load_errors": discovery["load_errors"],
            "restart_required_for_code_changes": True,
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Python strategy registry unavailable: {type(exc).__name__}") from exc
