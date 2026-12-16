"""The new-family package: the ONE format for `build-new-family` work.

    from family_package import FamilyPackage, load, save, validate

A family package is a single JSON manifest that captures everything
`build-new-family` knows about a would-be family plus the *missing* data a
contributor must supply. See specs/open-engine/plans/new-family-package.md.

The manifest has three layers:

  * identity   -- family / architecture / model_type / name_prefixes
  * derived    -- geometry (ModelSpec), gguf_keys, tensors, base + reasons,
                  catalogue points: everything the repo + nearest-recipe
                  scoring already derive (re-derivable, kept for determinism)
  * delta      -- keys (GGUF key -> spec field, the arch-specific mapping the
                  generic candidate builder does not read), overrides (spec
                  fields whose value differs from the file), new_tensors (roles
                  the pack map does not explain). The ONLY section a human must
                  fill; empty for a pure rename of an existing family.

`recipe` / `designs` point at real kernel code, present only when the delta is a
genuinely new op; absent when the family delegates to `base`.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

FORMAT = "oflm-family/1"

# The keys that may appear under `delta`. `gguf` is the arch-relative key
# (without the `general.architecture.` prefix); `pattern` is present when the
# key drives the layer-type pattern rather than a scalar field.
_DELTA_KEY_FIELDS = ("gguf", "field", "pattern")

# `pattern` values understood by the spec builder (linear-attention/full
# hybrids like qwen35 / qwen36moe read `full_attention_interval`).
_PATTERNS = ("full", "linear_full")


class PackageError(ValueError):
    """The manifest is malformed; the message names the field."""


@dataclass
class FamilyPackage:
    format: str = FORMAT
    family: str = ""
    architecture: str = ""
    model_type: str = ""
    name_prefixes: list[str] = field(default_factory=list)

    # derived facts (re-derivable, kept so a re-run and the contributor see the
    # same evidence and the consume step is deterministic)
    base: str = ""
    base_reasons: list[str] = field(default_factory=list)
    geometry: dict[str, Any] = field(default_factory=dict)
    gguf_keys: dict[str, Any] = field(default_factory=dict)
    tensors: list[Any] = field(default_factory=list)
    catalogue: dict[str, Any] = field(default_factory=dict)

    # research provenance (the --research stage): {paper, source_repo, found_via}.
    # `paper` is the arXiv/paper link heuristically found on the representative
    # model's repo -- provenance for the human/model doing the port, never a
    # gate: any plausible link is acceptable, and null is acceptable too.
    research: dict[str, Any] = field(default_factory=dict)

    # the missing data
    delta: dict[str, Any] = field(default_factory=dict)

    # optional real kernel code (present only for a new op)
    recipe: str = ""
    designs: str = ""
    validated: bool = False

    # ---- the delta, in a typed form
    def delta_keys(self) -> list[dict[str, str]]:
        return list(self.delta.get("keys") or [])

    def delta_overrides(self) -> list[dict[str, Any]]:
        return list(self.delta.get("overrides") or [])

    def delta_new_tensors(self) -> list[str]:
        return list(self.delta.get("new_tensors") or [])

    def delta_extra(self) -> dict[str, Any]:
        """Model-level extras merged into the spec's `extra`: a same-family arithmetic flag
        (the rotated basis, a router scale, ...) rather than a new-architecture key map. The
        recipe/engine read these off the spec, exactly as they read them off a GGUF header."""
        return dict(self.delta.get("extra") or {})

    @property
    def is_rename(self) -> bool:
        """A pure rename: base is set, and nothing under delta needs arithmetic."""
        return bool(self.base) and not (self.delta.get("keys") or self.delta.get("overrides")
                                        or self.delta.get("new_tensors") or self.delta.get("extra")
                                        or self.recipe)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Elide empty sections so a rename package is just identity + derived.
        for key in ("model_type", "name_prefixes", "base_reasons", "gguf_keys", "tensors",
                    "catalogue", "research", "delta", "recipe", "designs"):
            if not d[key]:
                d.pop(key, None)
        if not d.get("delta") and "delta" in d:
            d.pop("delta")
        return d


def validate(pkg: FamilyPackage) -> None:
    if pkg.format != FORMAT:
        raise PackageError(f"format {pkg.format!r} (expected {FORMAT!r})")
    if not pkg.family:
        raise PackageError("family is required")
    if not pkg.architecture:
        raise PackageError("architecture (the GGUF general.architecture) is required")
    if not pkg.base and not pkg.recipe:
        raise PackageError("base (the recipe to delegate to) is required when no recipe is supplied")
    if pkg.base == pkg.family and not pkg.delta:
        raise PackageError(f"base {pkg.base!r} equals family {pkg.family!r} with no delta; a "
                           "same-family package needs a delta (extra/keys/overrides/new_tensors)")
    delta = pkg.delta or {}
    for key in delta:
        if key not in ("keys", "overrides", "new_tensors", "extra"):
            raise PackageError(f"delta has unknown section {key!r} "
                               f"(have keys/overrides/new_tensors/extra)")
    if not isinstance(delta.get("extra", {}), dict):
        raise PackageError("delta.extra must be an object")
    research = pkg.research or {}
    if not isinstance(research, dict):
        raise PackageError("research must be an object")
    unknown_r = sorted(set(research) - {"paper", "source_repo", "found_via"})
    if unknown_r:
        raise PackageError(f"research has unknown field(s) {unknown_r} "
                           "(have paper/source_repo/found_via)")
    for entry in pkg.delta_keys():
        unknown = sorted(set(entry) - set(_DELTA_KEY_FIELDS))
        if unknown:
            raise PackageError(f"delta.keys entry has unknown field(s) {unknown}")
        if not entry.get("gguf"):
            raise PackageError("delta.keys entry is missing 'gguf'")
        if not entry.get("field") and not entry.get("pattern"):
            raise PackageError("delta.keys entry needs 'field' (a scalar) or 'pattern'")
        if entry.get("pattern") and entry["pattern"] not in _PATTERNS:
            raise PackageError(f"delta.keys pattern {entry['pattern']!r} "
                               f"(have {', '.join(_PATTERNS)})")
    for entry in pkg.delta_overrides():
        if "field" not in entry or "value" not in entry:
            raise PackageError("delta.overrides entries need 'field' and 'value'")


def load(path: Path | str) -> FamilyPackage:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PackageError(f"could not read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise PackageError(f"{path}: the manifest is not a JSON object")
    names = {f.name for f in fields(FamilyPackage)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise PackageError(f"{path}: unknown manifest field(s) {unknown}")
    pkg = FamilyPackage(**data)
    validate(pkg)
    return pkg


def save(pkg: FamilyPackage, path: Path | str) -> Path:
    validate(pkg)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pkg.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path


def from_parts(*, family: str, architecture: str, base: str, geometry: dict[str, Any],
               gguf_keys: dict[str, Any], tensors: list[Any], base_reasons: list[str],
               model_type: str = "", name_prefixes: list[str] | None = None,
               catalogue: dict[str, Any] | None = None,
               delta: dict[str, Any] | None = None,
               recipe: str = "", designs: str = "",
               research: dict[str, Any] | None = None) -> FamilyPackage:
    """Build a package from the emit step's derived facts + an empty delta."""
    return FamilyPackage(
        family=family, architecture=architecture, base=base, model_type=model_type,
        name_prefixes=list(name_prefixes or []), geometry=geometry,
        gguf_keys=gguf_keys, tensors=tensors, base_reasons=list(base_reasons),
        catalogue=dict(catalogue or {}), delta=dict(delta or {}),
        recipe=recipe, designs=designs, research=dict(research or {}),
    )


def render_research(pkg: FamilyPackage, weight_file: str = "") -> str:
    """A human-readable RESEARCH.md rendered from the manifest (not a second
    source of truth)."""
    g = pkg.geometry or {}
    lines = [
        f"# Build report: {pkg.architecture} ({pkg.family})",
        "",
        f"- architecture: `{pkg.architecture}`",
        f"- family: `{pkg.family}`",
        f"- base / nearest recipe: `{pkg.base or '(none)'}`",
        f"- weight file: `{weight_file or '(not recorded)'}`",
        f"- paper: {pkg.research.get('paper') or '(none found)'}",
        f"- tensors: {len(pkg.tensors)}",
        "",
        "## Nearest recipe",
        "",
    ]
    lines += [f"- {r}" for r in pkg.base_reasons] or ["- (no geometry reasons recorded)"]
    lines += [
        "",
        "## Geometry",
        "",
        "```json",
        json.dumps(g, indent=2, sort_keys=True),
        "```",
        "",
        "## Missing data (delta)",
        "",
        "What the nearest recipe does not explain; the consume step turns this",
        "into a spec builder + recipe. Empty for a pure rename.",
        "",
        "```json",
        json.dumps(pkg.delta or {}, indent=2, sort_keys=True),
        "```",
        "",
        "## GGUF keys",
        "",
        "```json",
        json.dumps(pkg.gguf_keys, indent=2, sort_keys=True),
        "```",
        "",
    ]
    return "\n".join(lines)
