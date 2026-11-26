"""
What the installed transformers library itself says about each model family in
a survey (tools/hf-survey.mjs): no network, no weights.

    .venv/bin/python tools/hf_family_defaults.py survey/hf-2026-11-25

For every model_type found in the survey's configs that transformers knows,
writes into <dir>/library.json:

    defaults      the config class's default for every setting, which is what
                  a key missing from config.json means
    attrs_read    the config attributes the family's modeling code reads; a
                  setting in a config that is not among them does nothing in
                  the reference implementation
    files         the configuration_*.py / modeling_*.py that define the
                  family, with a hash, for studying what the code hardcodes

A composite (vision + text) family is recorded under its text config's
model_type too, since that is the one the converter reads.
"""

import glob
import hashlib
import inspect
import json
import os
import re
import sys

import transformers
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

ATTR = re.compile(r"\bconfig\.([a-zA-Z_][a-zA-Z_0-9]*)")


def plain(value):
    """JSON-safe: nested configs and odd objects become their dict or repr."""
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return repr(value)            # JSON has no inf or nan
    if isinstance(value, dict):
        return plain_dict(value)
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    try:
        json.dumps(value, allow_nan=False)
        return value
    except (TypeError, ValueError):
        if hasattr(value, "to_dict"):
            return plain_dict(value.to_dict())
        return repr(value)


def plain_dict(d):
    return {k: plain(v) for k, v in d.items()}


def describe(model_type):
    cls = CONFIG_MAPPING[model_type]
    cfg = cls()
    module_file = inspect.getsourcefile(cls)
    folder = os.path.dirname(module_file)
    files, read = [], set()
    for path in sorted(glob.glob(os.path.join(folder, "configuration_*.py")) +
                       glob.glob(os.path.join(folder, "modeling_*.py"))):
        with open(path, "rb") as f:
            raw = f.read()
        files.append({"path": os.path.relpath(path, os.path.dirname(transformers.__file__)),
                      "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)})
        if os.path.basename(path).startswith("modeling_"):
            read |= set(ATTR.findall(raw.decode("utf-8", "replace")))
    out = {"config_class": cls.__name__, "defaults": plain_dict(cfg.to_dict()),
           "attrs_read": sorted(read), "files": files}
    # The same code serves the text config of a composite family.
    sub = getattr(cfg, "text_config", None)
    extra = {}
    if sub is not None and hasattr(sub, "to_dict") and getattr(sub, "model_type", None):
        extra[sub.model_type] = {**out, "config_class": type(sub).__name__,
                                 "defaults": plain_dict(sub.to_dict())}
    return out, extra


def main():
    root = sys.argv[1]
    types = set()
    for path in glob.glob(os.path.join(root, "raw", "*", "config.json")):
        try:
            with open(path) as f:
                cfg = json.load(f)
        except (OSError, ValueError):
            continue
        types.add(cfg.get("model_type"))
        if isinstance(cfg.get("text_config"), dict):
            types.add(cfg["text_config"].get("model_type"))
    types.discard(None)
    out, missing = {}, []
    for t in sorted(types):
        if t in out:
            continue
        if t not in CONFIG_MAPPING:
            missing.append(t)
            continue
        try:
            info, extra = describe(t)
        except Exception as e:                                   # noqa: BLE001
            missing.append(f"{t} ({type(e).__name__})")
            continue
        out[t] = info
        for k, v in extra.items():
            out.setdefault(k, v)
    meta = {"transformers": transformers.__version__}
    for v in out.values():
        v.update(meta)
    with open(os.path.join(root, "library.json"), "w") as f:
        json.dump(out, f, allow_nan=False)
    print(f"{len(out)} families described from transformers {transformers.__version__}; "
          f"{len(missing)} not in this version: {', '.join(missing)}")


if __name__ == "__main__":
    main()
