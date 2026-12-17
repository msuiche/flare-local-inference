# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""The configuration file: its schema, built-in values, and precedence under flags.

A flag overrides the configuration file, which overrides the recipe. Every
resolved setting carries the source that supplied it.
"""

import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from ignition.errors import UsageError
from ignition.parameters import AUTOTUNE_EFFORTS

DEFAULT_PATH = Path("~/.config/flare/config.toml")

_SECTIONS = {
    "publishing": {"signing_key": str, "namespace": str, "official_source": str},
    "server": {"host": str, "port": int, "api_key": str, "api_key_file": str, "advertise": bool,
               "scheduler_policy": str, "thinking_token_budget": int,
               "scheduler_checkpoint_extra_work_fraction": (int, float),
               "sleep_on_idle": str, "sleep_on_idle_level": str, "wake_on_request": bool},
    "defaults": {"model": str, "max_concurrency": int, "embedding_table_storage": str},
    "memory": {"reserve": str, "limit": str, "kv_cache_limit": str,
               "pool_vram": str, "pool_ram": str, "kv_cache_extend": str},
    "preparation": {"compile_workers": int, "autotune_effort": str, "checkpoint_token_file": str, "checkout": str},
    "prefix_cache": {"memory": str, "disk_limit": str, "drain_on_shutdown": str, "max_age": str,
                     "compression": str, "background_batch_bytes": str,
                     "pool": str, "pool_ca": str},
    "paths": {"hub_cache": str, "kernel_cache": str, "core_cache": str, "export_staging": str,
              "prefix_cache": str, "video_dir": str, "audio_voices_dir": str, "cuda": str},
    "roce": {"devices": list, "traffic_class": int},
}
# A host opens at most this many RoCE devices (`roce_fabric::MAX_DEVICES` in Helios).
_MAX_ROCE_DEVICES = 4
_MODEL_KEYS = {"max_concurrency": int, "served_model_name": str, "embedding_table_storage": str}
# Empty prefix-cache values leave the decision to Flare, which derives them from the host.
_BUILT_IN = {
    "server.host": "127.0.0.1", "server.port": 8000, "server.api_key": "", "server.api_key_file": "",
    "server.advertise": True,
    "server.scheduler_policy": "balanced",
    "server.thinking_token_budget": None,
    "server.scheduler_checkpoint_extra_work_fraction": 0.05,
    "server.sleep_on_idle": "off",
    "server.sleep_on_idle_level": "auto",
    "server.wake_on_request": False,
    "defaults.embedding_table_storage": "auto",
    "memory.reserve": "0",
    "memory.limit": "",
    "memory.kv_cache_limit": "auto",
    "memory.pool_vram": "",
    "memory.pool_ram": "",
    "memory.kv_cache_extend": "auto",
    "preparation.compile_workers": 0,
    "preparation.autotune_effort": "default",
    "preparation.checkpoint_token_file": "~/.config/flare/agent.token",
    "preparation.checkout": "",
    "prefix_cache.memory": "", "prefix_cache.disk_limit": "", "prefix_cache.drain_on_shutdown": "", "prefix_cache.max_age": "off",
    "prefix_cache.compression": "off",
    "prefix_cache.background_batch_bytes": "",
    "prefix_cache.pool": "", "prefix_cache.pool_ca": "",
    "paths.hub_cache": "~/.cache/huggingface/hub", "paths.kernel_cache": "~/.cache/flare/kernels",
    "paths.core_cache": "~/.cache/flare/cores",
    "paths.export_staging": "",
    "paths.prefix_cache": "",
    "paths.video_dir": "~/.cache/flare/videos",
    "paths.audio_voices_dir": "~/.cache/flare/voices",
    "paths.cuda": "",
    "roce.devices": (),
    "roce.traffic_class": 0,
}
_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:([KMGT])(?:iB|B)?)?", re.IGNORECASE)


def parse_size(text: str, what: str = "memory size") -> int:
    """Parse a byte count with an optional binary K, M, G, or T suffix."""
    match = _SIZE.fullmatch(text.strip())
    if match is None:
        raise UsageError(f'{what} {text!r} must be a number with an optional K, M, G, or T suffix, such as "16G"')
    return int(float(match[1]) * (1 << 10 * " KMGT".index((match[2] or " ").upper())))


def _validate_pool_memory_limit(text: str, what: str) -> None:
    """Validate a `[memory] pool_vram` or `pool_ram` limit matching `PoolMemoryLimit`."""
    value = text.strip()
    if not value or value == "0":
        return
    message = (
        f"{what} {text!r} must be a nonnegative size (0, 12G), a reserve (-8G), "
        "or a fraction in [0, 1] (0.25)"
    )
    reserve = value.startswith("-")
    number = value[1:] if reserve else value
    if any(ch.isascii() and ch.isalpha() for ch in number):
        try:
            nbytes = parse_size(number, what)
        except (UsageError, OverflowError) as error:
            raise UsageError(message) from error
        if nbytes >= (1 << 64):
            raise UsageError(message)
        return
    if reserve or not number or not all(ch.isascii() and (ch.isdigit() or ch == ".") for ch in number):
        raise UsageError(message)
    try:
        fraction = float(number)
    except ValueError as error:
        raise UsageError(message) from error
    if not (math.isfinite(fraction) and 0.0 <= fraction <= 1.0):
        raise UsageError(message)


def _validate_memory_limit(text: str, what: str) -> None:
    """Validate `[memory] limit` matching `MemoryLimit`."""
    value = text.strip()
    if not value:
        return
    message = (
        f"{what} {text!r} must be a positive size (30G), a reserve (-30G), "
        "or a fraction greater than zero and at most one (0.8)"
    )
    reserve = value.startswith("-")
    number = value[1:] if reserve else value
    if any(ch.isascii() and ch.isalpha() for ch in number):
        try:
            nbytes = parse_size(number, what)
        except (UsageError, OverflowError) as error:
            raise UsageError(message) from error
        if nbytes >= (1 << 64) or (nbytes == 0 and not reserve):
            raise UsageError(message)
        return
    if reserve or not number or not all(ch.isascii() and (ch.isdigit() or ch == ".") for ch in number):
        raise UsageError(message)
    try:
        fraction = float(number)
    except ValueError as error:
        raise UsageError(message) from error
    if not (math.isfinite(fraction) and 0.0 < fraction <= 1.0):
        raise UsageError(message)


def _validate_kv_cache_limit(text: str, what: str) -> None:
    """Validate `[memory] kv_cache_limit` matching `KvCacheLimit`."""
    value = text.strip()
    if not value or value in ("auto", "memory", "context", "concurrency"):
        return
    if value.isascii() and value.isdigit():
        count = int(value)
        if 1 <= count < (1 << 64):
            return
    raise UsageError(
        f"{what} {text!r} must be auto, memory, context, concurrency, or a positive token count"
    )


def _validate_kv_cache_extend(text: str, what: str) -> None:
    """Validate `[memory] kv_cache_extend` matching `KvCacheExtend`."""
    value = text.strip()
    if not value:
        return
    lower = value.lower()
    if lower in ("off", "auto", "ram"):
        return
    message = (
        f"{what} {text!r} must be off, auto, ram, or a positive token count (512k, 2M)"
    )
    suffix = value[-1]
    if suffix in ("k", "K"):
        digits, mult = value[:-1], 1_000
    elif suffix in ("m", "M"):
        digits, mult = value[:-1], 1_000_000
    elif suffix.isascii() and suffix.isdigit():
        digits, mult = value, 1
    else:
        raise UsageError(message)
    if not digits or not all(ch.isascii() and ch.isdigit() for ch in digits):
        raise UsageError(message)
    count = int(digits) * mult
    if count <= 0 or count >= (1 << 64):
        raise UsageError(message)


@dataclass(frozen=True)
class Setting:
    value: object
    source: str


class Configuration:
    """Validated configuration file contents; an absent default file is empty."""

    def __init__(self, path: Path, values: dict, exists: bool):
        self.path, self.values, self.exists = path, values, exists

    @classmethod
    def load(cls, path: Path | None = None) -> "Configuration":
        resolved = (DEFAULT_PATH if path is None else Path(path)).expanduser()
        if not resolved.is_file():
            if path is not None:
                raise UsageError(f"configuration file {resolved} does not exist")
            return cls(resolved, {}, False)
        try:
            values = tomllib.loads(resolved.read_text())
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
            raise UsageError(f"{resolved}: {error}") from error
        for section, table in values.items():
            if section == "paths" and isinstance(table, dict) and "package_cache" in table:
                if "core_cache" in table:
                    raise UsageError(f"{resolved}: use only core_cache in [paths]; package_cache is its legacy alias")
                table["core_cache"] = table.pop("package_cache")
            if section == "models" and isinstance(table, dict):
                for alias, overrides in table.items():
                    cls._validate(resolved, f'models."{alias}"', overrides, _MODEL_KEYS)
            elif section in _SECTIONS:
                cls._validate(resolved, section, table, _SECTIONS[section])
            else:
                raise UsageError(f"{resolved}: unknown section [{section}]")
        configuration = cls(resolved, values, True)
        server_tbl = values.get("server", {})
        if isinstance(server_tbl, dict):
            if str(server_tbl.get("api_key", "")).strip() and str(server_tbl.get("api_key_file", "")).strip():
                raise UsageError(f"{resolved}: api_key and api_key_file in [server] are mutually exclusive")
        memory_tbl = values.get("memory", {})
        if isinstance(memory_tbl, dict):
            if str(memory_tbl.get("reserve", "")).strip() and str(memory_tbl.get("limit", "")).strip():
                raise UsageError(f"{resolved}: limit and reserve in [memory] are mutually exclusive")
        prefix_tbl = values.get("prefix_cache", {})
        if isinstance(prefix_tbl, dict):
            pool_val = str(prefix_tbl.get("pool", "")).strip()
            pool_ca_val = str(prefix_tbl.get("pool_ca", "")).strip()
            if pool_ca_val and not pool_val.startswith("tls:"):
                raise UsageError(f"{resolved}: pool_ca in [prefix_cache] requires a tls: pool address")
        parse_size(configuration.get("memory.reserve").value)
        mem_limit = configuration.get("memory.limit").value
        if mem_limit.strip():
            _validate_memory_limit(mem_limit, "memory limit")
        kv_limit = configuration.get("memory.kv_cache_limit").value
        if kv_limit.strip():
            _validate_kv_cache_limit(kv_limit, "memory kv_cache_limit")
        for key in ("memory.pool_vram", "memory.pool_ram"):
            value = configuration.get(key).value
            if value.strip():
                _validate_pool_memory_limit(value, key.replace(".", " "))
        kv_extend = configuration.get("memory.kv_cache_extend").value
        if kv_extend.strip():
            _validate_kv_cache_extend(kv_extend, "memory kv_cache_extend")
        for key in ("prefix_cache.memory", "prefix_cache.disk_limit"):
            if configuration.get(key).value:
                parse_size(configuration.get(key).value, key.replace(".", " "))
        background_batch = configuration.get("prefix_cache.background_batch_bytes").value
        if background_batch.strip():
            try:
                batch_bytes = parse_size(background_batch, "prefix_cache background_batch_bytes")
            except OverflowError as error:
                raise UsageError(
                    f"prefix_cache background_batch_bytes {background_batch!r} must be between 1M and 16M"
                ) from error
            if not (1 << 20) <= batch_bytes <= (16 << 20):
                raise UsageError(
                    f"prefix_cache background_batch_bytes {background_batch!r} must be between 1M and 16M"
                )
        return configuration

    @staticmethod
    def _validate(path, section, table, schema):
        if not isinstance(table, dict):
            raise UsageError(f"{path}: [{section}] must be a table")
        for key, value in table.items():
            if key not in schema:
                raise UsageError(f"{path}: unknown key {key} in [{section}]")
            expected = schema[key]
            if type(value) not in (expected if isinstance(expected, tuple) else (expected,)):
                name = "a number" if isinstance(expected, tuple) else expected.__name__
                raise UsageError(f"{path}: {key} in [{section}] must be {name}")
            if key == "scheduler_policy" and value.strip() not in ("", "balanced", "throughput", "interactive"):
                raise UsageError(f"{path}: scheduler_policy in [{section}] must be balanced, throughput, or interactive")
            if key == "embedding_table_storage" and value.strip().lower() not in ("", "auto", "disk", "ram", "hybrid"):
                raise UsageError(f"{path}: embedding_table_storage in [{section}] must be auto, disk, ram, or hybrid")
            if key == "served_model_name" and not value.strip():
                raise UsageError(f"{path}: served_model_name in [{section}] must not be empty")
            if key == "scheduler_checkpoint_extra_work_fraction" and not (0 <= value <= 1 and math.isfinite(value)):
                raise UsageError(f"{path}: {key} in [{section}] must be finite and between zero and one")
            if key == "sleep_on_idle":
                text = value.strip()
                if text in ("", "off"):
                    continue
                match = re.fullmatch(r"([0-9.eE+\-]+)(s|m|h)?", text)
                try:
                    raw = float(match[1]) if match else float("nan")
                    seconds = raw * {None: 1, "s": 1, "m": 60, "h": 3600}[match[2]] if match else float("nan")
                except ValueError:
                    raw = float("nan")
                    seconds = float("nan")
                if not (math.isfinite(raw) and raw > 0 and math.isfinite(seconds) and 1 <= seconds < 2**63 and seconds.is_integer()):
                    raise UsageError(
                        f"{path}: sleep_on_idle in [{section}] must be off or a positive whole-second duration of at least 1s (such as 5m or 300s)"
                    )
            if key == "sleep_on_idle_level" and value.strip().lower() not in ("", "auto", "1", "2"):
                raise UsageError(f"{path}: sleep_on_idle_level in [{section}] must be 1, 2, or auto")
            if key in ("drain_on_shutdown", "max_age"):
                text = value.strip()
                if text in (("", "on", "off", "0") if key == "drain_on_shutdown" else ("", "off")):
                    continue
                match = re.fullmatch(r"([0-9.eE+\-]+)(ms|s|m|h)?", text)
                try:
                    seconds = float(match[1]) * {None: 1, "ms": .001, "s": 1, "m": 60, "h": 3600}[match[2]] if match else 0
                except ValueError:
                    seconds = 0
                if not 0.5e-9 < seconds < 2**63:
                    raise UsageError(f'prefix_cache {key} {text!r} must be {"on, " if key == "drain_on_shutdown" else ""}off, or a positive duration such as 90s or 2m')
            if key == "compression" and value.strip() not in ("", "off", "cpu", "gpu"):
                raise UsageError(f"{path}: compression in [{section}] must be off, cpu, or gpu")
            if key == "autotune_effort" and value not in AUTOTUNE_EFFORTS:
                raise UsageError(f"{path}: autotune_effort must be one of {', '.join(AUTOTUNE_EFFORTS)}")
            if key == "port" and not 1 <= value <= 65535:
                raise UsageError(f"{path}: port in [{section}] must be 1 through 65535")
            if key == "thinking_token_budget" and not 1 <= value <= 2**32 - 1:
                raise UsageError(f"{path}: thinking_token_budget in [{section}] must be a positive 32-bit integer")
            if key in ("max_concurrency", "compile_workers") and value < 1:
                raise UsageError(f"{path}: {key} in [{section}] must be at least 1")
            if key == "traffic_class" and not 0 <= value <= 255:
                raise UsageError(f"{path}: traffic_class in [{section}] must be 0 through 255")
            if key == "devices":
                if len(value) > _MAX_ROCE_DEVICES:
                    raise UsageError(f"{path}: devices in [{section}] names {len(value)} devices; "
                                     f"a host opens at most {_MAX_ROCE_DEVICES}")
                for index, name in enumerate(value):
                    if type(name) is not str or not name or name.strip() != name or "/" in name:
                        raise UsageError(f"{path}: devices in [{section}] lists {name!r}, which is not an RDMA "
                                         "device name")
                    if name in value[:index]:
                        raise UsageError(f"{path}: devices in [{section}] names {name} twice")

    def get(self, key: str, flag=None) -> Setting:
        """Resolve `section.key` from a flag, the file, or the built-in value."""
        if flag is not None:
            return Setting(flag, "flag")
        section, name = key.split(".")
        if name in self.values.get(section, {}):
            return Setting(self.values[section][name], f"[{section}]")
        if key == "paths.core_cache":
            canonical = Path("~/.cache/flare/cores").expanduser()
            legacy = canonical.with_name("packages")
            if not canonical.exists() and legacy.is_dir():
                return Setting(str(legacy), "default")
        return Setting(_BUILT_IN[key], "default")

    @property
    def model(self) -> str | None:
        return self.values.get("defaults", {}).get("model")

    def max_concurrency(self, alias: str, recipe_default: int, flag: int | None = None) -> Setting:
        if flag is not None:
            return Setting(flag, "flag")
        for section, table in ((f'[models."{alias}"]', self.values.get("models", {}).get(alias, {})),
                               ("[defaults]", self.values.get("defaults", {}))):
            if "max_concurrency" in table:
                return Setting(table["max_concurrency"], section)
        return Setting(recipe_default, "recipe")

    @property
    def reserve_bytes(self) -> int:
        return parse_size(self.get("memory.reserve").value)

    def directory(self, name: str) -> Path | None:
        """Return a `[paths]` entry with the home directory expanded, or None when it is empty."""
        value = self.get(f"paths.{name}").value
        return Path(value).expanduser() if value else None

    def write_initial(self, model: str, max_concurrency: int) -> None:
        """Create the file with every resolved value present as a comment."""
        lines = [
            "# Flare configuration. Every key is optional; remove a leading # to set it.",
            "", "[publishing]",
            "", "[server]",
            f'# host = "{self.get("server.host").value}"',
            f'# port = {self.get("server.port").value}',
            '# api_key = ""                    # empty: no authentication',
            '# thinking_token_budget = 1536    # omitted: no default reasoning cap',
            "", "[defaults]",
            f'# model = "{model}"',
            f"# max_concurrency = {max_concurrency}",
            "", "[preparation]",
            '# compile_workers = 24           # CPU processes per host; default: automatic, bounded by memory',
            '# autotune_effort = "default"    # off, default, audit',
            "", "[memory]",
            f'# reserve = "{self.get("memory.reserve").value}"'
            "                   # GPU memory left untouched for processes that start later",
            "", "[paths]",
            f'# hub_cache = "{self.get("paths.hub_cache").value}"',
            f'# kernel_cache = "{self.get("paths.kernel_cache").value}"',
            f'# core_cache = "{self.get("paths.core_cache").value}"',
            '# export_staging = ""            # rank files an export assembles from; empty: beside the core',
            '# cuda = "/opt/cuda"              # explicit CUDA toolkit directory for native builds',
        ]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(lines) + "\n")
