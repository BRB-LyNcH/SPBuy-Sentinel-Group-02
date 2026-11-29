"""
Which two models does the ETL retrain? (the champion and the challenger)

Order of preference, checked at the start of every run:

  0. "all" (CLI --all-models or --champions all): every version of every team model    -> source "all"
  1. an explicit list passed by the caller (CLI --champions owner:version ...)           -> source "cli"
  2. the MLflow model registry: aliases "champion" and "challenger" on the registered
     model (default "spbuy-fraud-detector"). Each alias -> a model version -> the run
     that produced it -> that run's tags owner + version, e.g. joshua / v2_hgb          -> source "registry"
  3. the pinned pair below (used when MLflow cannot be reached, the registered model or an
     alias is missing, or an alias points at something we cannot retrain)               -> source "pinned"

Falling back is never silent: the reason is logged and returned in ChampionSelection.reason.
If only ONE alias is usable we fall back for BOTH, so the pair is never half registry / half pinned.

A name only counts as retrainable when src/models/<owner>_models.py exists AND offers that version.

Moving a champion without touching code: in the MLflow UI (Model registry > spbuy-fraud-detector) move the
"champion" / "challenger" alias to another model version. Retraining never moves aliases itself.

Configuration (all optional)
    MLFLOW_TRACKING_URI (or MFLOW)    the team server; a browser-style '/#/' ending is stripped
    MLFLOW_REGISTERED_MODEL           registered model name (default spbuy-fraud-detector)
    MLFLOW_HTTP_REQUEST_TIMEOUT       seconds per call; this module defaults it to 10 for the reachability check
                                      and does not retry, so a dead server costs seconds, not minutes

Show what a run would use:
    python -m src.etl.champions
    python -m src.etl.champions --champions joshua:v2_hgb joshua:v3_hgb_tuned
"""
from __future__ import annotations

import argparse
import importlib
import logging
import os
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

REGISTERED_MODEL = "spbuy-fraud-detector"
ALIASES = ("champion", "challenger")


@dataclass(frozen=True)
class Champion:
    owner: str                    # module src/models/<owner>_models.py and MLflow tag "owner"
    version: str                  # version name inside that module, and MLflow tag "version"
    slot: str = "pinned"          # champion / challenger / pinned / cli
    run_id: str | None = None     # the run the registry version came from (registry source only)
    model_version: str | None = None

    @property
    def label(self) -> str:
        return f"{self.owner}:{self.version}"


# The two models the team chose (both Joshua's: v2_hgb = champion, v3_hgb_tuned = challenger).
# Used only as the fallback; to change the real champions, move the registry aliases.
PINNED_CHAMPIONS = (
    Champion("joshua", "v2_hgb", slot="champion"),
    Champion("joshua", "v3_hgb_tuned", slot="challenger"),
)


class ChampionError(ValueError):
    """The champion list is unusable (unknown owner/version, duplicate, wrong count)."""


@dataclass
class ChampionSelection:
    champions: list[Champion]
    source: str                                  # "cli" | "registry" | "pinned"
    reason: str = ""                             # why we are not on the registry (empty when source is registry/cli)
    registered_model: str = REGISTERED_MODEL
    details: list[str] = field(default_factory=list)

    def describe(self) -> str:
        names = ", ".join(f"{c.slot}={c.label}" for c in self.champions)
        return f"champions from {self.source}: {names}" + (f" ({self.reason})" if self.reason else "")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def known_versions(owner: str) -> list[str]:
    """Versions that src/models/<owner>_models.py can train. Raises ChampionError if the module is missing."""
    name = f"src.models.{owner}_models"
    try:
        mod = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name == name:
            raise ChampionError(f"no model module {name}.py for owner '{owner}'") from exc
        raise
    versions = getattr(mod, "VERSIONS", None)
    if versions is None and hasattr(mod, "build_models"):
        try:
            versions = list(mod.build_models().keys())
        except TypeError:        # build_models needs arguments: not expected for the other modules
            versions = None
    if versions is None:
        raise ChampionError(f"{name} does not list its versions (VERSIONS or build_models())")
    return list(versions)


def validate(champions: list[Champion], expected: int | None = 2) -> list[Champion]:
    """Every champion must be retrainable, no duplicates, and exactly `expected` of them (None = any number)."""
    if expected is not None and len(champions) != expected:
        raise ChampionError(f"expected {expected} champion models, got {len(champions)}: {[c.label for c in champions]}")
    if len({c.label for c in champions}) != len(champions):
        raise ChampionError(f"the same model is listed twice: {[c.label for c in champions]}")
    for c in champions:
        versions = known_versions(c.owner)
        if c.version not in versions:
            raise ChampionError(f"{c.owner}_models has no version '{c.version}' (it offers {versions})")
    return champions


ALL_MODELS = "all"     # --champions all / --all-models: retrain every version of every team model


def all_models() -> list[Champion]:
    """Every version of every team model module (src/models/<owner>_models.py), e.g. 7 models for 3 members.

    Used when the whole team's models must be retrained on old + new data, not only the champion pair.
    """
    import pkgutil
    import src.models as models_pkg
    owners = sorted(name[:-len("_models")] for _, name, is_pkg in pkgutil.iter_modules(models_pkg.__path__)
                    if not is_pkg and name.endswith("_models"))
    out = [Champion(owner, version, slot="all") for owner in owners for version in known_versions(owner)]
    if not out:
        raise ChampionError("no team model modules found under src/models/")
    return out


def wants_all(override) -> bool:
    """True for --champions all / champions=["all"]."""
    return bool(override) and len(override) == 1 and isinstance(override[0], str) and override[0].strip().lower() == ALL_MODELS


def parse_champions(specs: list[str]) -> list[Champion]:
    """['joshua:v2_hgb', 'zin:v2_extra_trees'] -> Champion objects (slot 'cli')."""
    out = []
    for s in specs:
        owner, sep, version = s.partition(":")
        if not sep or not owner or not version:
            raise ChampionError(f"'{s}' is not owner:version (example: joshua:v2_hgb)")
        out.append(Champion(owner.strip().lower(), version.strip(), slot="cli"))
    return out


# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------
def _tracking_uri() -> str | None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    raw = os.getenv("MLFLOW_TRACKING_URI") or os.getenv("MFLOW")
    return raw.split("#")[0].rstrip("/") if raw else None


def connect_mlflow():
    """Return (client, '') when the tracking server answers, else (None, reason). Quick: short timeout, no retries."""
    uri = _tracking_uri()
    if not uri:
        return None, "MLFLOW_TRACKING_URI is not set"
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
        mlflow.set_tracking_uri(uri)
        client = MlflowClient(tracking_uri=uri)
        client.search_experiments(max_results=1)           # a real round trip to the server
        return client, ""
    except Exception as exc:  # noqa: BLE001 - any failure means "fall back"
        return None, f"cannot reach MLflow at {uri} ({type(exc).__name__}: {str(exc)[:120]})"


def _from_registry(client, registered_model: str) -> tuple[list[Champion], str]:
    """Resolve both aliases. Returns (champions, '') or ([], reason)."""
    found, problems = [], []
    for alias in ALIASES:
        try:
            mv = client.get_model_version_by_alias(registered_model, alias)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"alias '{alias}' not found on '{registered_model}' ({type(exc).__name__})")
            continue
        try:
            tags = client.get_run(mv.run_id).data.tags
        except Exception as exc:  # noqa: BLE001
            problems.append(f"alias '{alias}' -> version {mv.version}: its run {mv.run_id} cannot be read ({type(exc).__name__})")
            continue
        owner, version = (tags.get("owner") or "").lower(), tags.get("version") or ""
        if not owner or not version:
            problems.append(f"alias '{alias}' -> version {mv.version}: run has no owner/version tags")
            continue
        found.append(Champion(owner, version, slot=alias, run_id=mv.run_id, model_version=str(mv.version)))
    if problems:
        return [], "; ".join(problems)
    try:
        validate(found)
    except ChampionError as exc:
        return [], f"registry aliases are not retrainable: {exc}"
    return found, ""


def resolve_champions(override: list[str] | list[Champion] | None = None, registered_model: str | None = None,
                      client=None) -> ChampionSelection:
    """Pick the champions for this run (CLI override > registry aliases > pinned). Never raises for MLflow problems."""
    model = registered_model or os.getenv("MLFLOW_REGISTERED_MODEL", REGISTERED_MODEL)
    if wants_all(override):
        sel = ChampionSelection(validate(all_models(), expected=None), "all", registered_model=model)
        log.info("retraining ALL team models (%d): %s", len(sel.champions), ", ".join(c.label for c in sel.champions))
        return sel
    if override:
        champs = parse_champions(override) if isinstance(override[0], str) else list(override)
        sel = ChampionSelection(validate(champs), "cli", registered_model=model)
        log.info(sel.describe())
        return sel

    reason = ""
    if client is None:
        client, reason = connect_mlflow()
    if client is not None:
        champs, reason = _from_registry(client, model)
        if champs:
            sel = ChampionSelection(champs, "registry", registered_model=model)
            log.info(sel.describe())
            return sel
    reason = reason or "registry not available"
    pinned = validate(list(PINNED_CHAMPIONS))
    sel = ChampionSelection(pinned, "pinned", reason=reason, registered_model=model)
    log.warning("Using the PINNED champions: %s", reason)
    log.info(sel.describe())
    return sel


def main() -> None:
    p = argparse.ArgumentParser(description="Show which champion models the ETL would retrain.")
    p.add_argument("--champions", nargs="+", metavar="OWNER:VERSION", default=None)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    sel = resolve_champions(a.champions)
    print(sel.describe())


if __name__ == "__main__":
    main()
