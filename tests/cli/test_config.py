# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration file validation and precedence."""

from types import SimpleNamespace

import pytest

from ignition.cli.config import Configuration, Setting, parse_size
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, RecipeParameters


def load(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    return Configuration.load(path)


def test_absent_default_file_yields_built_in_values(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    configuration = Configuration.load()
    assert not configuration.exists and configuration.path == tmp_path / ".config/flare/config.toml"
    assert configuration.get("server.host") == Setting("127.0.0.1", "default")
    assert configuration.get("server.port") == Setting(8000, "default")
    assert configuration.get("server.thinking_token_budget") == Setting(None, "default")
    assert configuration.get("server.advertise") == Setting(True, "default")
    assert configuration.reserve_bytes == 0 and configuration.model is None
    assert configuration.directory("hub_cache") == tmp_path / ".cache/huggingface/hub"
    assert configuration.directory("kernel_cache") == tmp_path / ".cache/flare/kernels"
    assert configuration.directory("cuda") is None


def test_an_explicit_missing_file_is_a_usage_error(tmp_path):
    with pytest.raises(UsageError, match="does not exist"):
        Configuration.load(tmp_path / "absent.toml")


def test_core_cache_accepts_legacy_setting_without_moving_files(tmp_path):
    cache = tmp_path / "downloaded"
    cache.mkdir()
    artifact = cache / "model.safetensors"
    artifact.write_bytes(b"retained model")
    configuration = load(tmp_path, f'[paths]\npackage_cache = "{cache.as_posix()}"\n')
    assert configuration.directory("core_cache") == cache
    assert artifact.read_bytes() == b"retained model"
    with pytest.raises(UsageError, match="use only core_cache"):
        load(tmp_path, '[paths]\ncore_cache = "one"\npackage_cache = "two"\n')


def test_core_cache_defaults_find_existing_downloads(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    configuration = Configuration.load()
    canonical = tmp_path / ".cache/flare/cores"
    legacy = canonical.with_name("packages")
    assert configuration.directory("core_cache") == canonical
    legacy.mkdir(parents=True)
    assert configuration.directory("core_cache") == legacy
    canonical.mkdir()
    assert configuration.directory("core_cache") == canonical
    explicit = load(tmp_path, '[paths]\ncore_cache = "D:/FlareCores"\n')
    assert explicit.directory("core_cache").as_posix() == "D:/FlareCores"


def test_flags_override_the_file_which_overrides_the_recipe(tmp_path):
    configuration = load(tmp_path, """
[server]
host = "0.0.0.0"
port = 9000
advertise = false
thinking_token_budget = 1536

[defaults]
model = "qwen3.8-flash"
max_concurrency = 6

[memory]
reserve = "16G"

[models."qwen3.8-flash"]
max_concurrency = 2
""")
    assert configuration.get("server.host") == Setting("0.0.0.0", "[server]")
    assert configuration.get("server.port") == Setting(9000, "[server]")
    assert configuration.get("server.port", 7000) == Setting(7000, "flag")
    assert configuration.get("server.thinking_token_budget") == Setting(1536, "[server]")
    assert configuration.get("server.advertise") == Setting(False, "[server]")
    assert configuration.model == "qwen3.8-flash" and configuration.reserve_bytes == 16 << 30

    assert configuration.max_concurrency("qwen3.8-flash", 4) == Setting(2, '[models."qwen3.8-flash"]')
    assert configuration.max_concurrency("glm-5.3-flash", 4) == Setting(6, "[defaults]")
    assert configuration.max_concurrency("qwen3.8-flash", 4, 9) == Setting(9, "flag")


def test_prefix_cache_settings_validate(tmp_path):
    configuration = load(tmp_path, "[prefix_cache]\nmemory = \"4G\"\n")
    assert configuration.get("prefix_cache.memory") == Setting("4G", "[prefix_cache]")
    assert configuration.directory("prefix_cache") is None
    with pytest.raises(UsageError, match="prefix_cache disk_limit"):
        load(tmp_path, "[prefix_cache]\ndisk_limit = \"lots\"\n")
    for transport in ("nvme", "staged", "direct"):
        with pytest.raises(UsageError, match="disk_transport"):
            load(tmp_path, f'[prefix_cache]\ndisk_transport = "{transport}"\n')

    assert configuration.get("prefix_cache.max_age") == Setting("off", "default")
    for value in ("off", "2h", "0.5s"):
        assert load(tmp_path, f'[prefix_cache]\nmax_age="{value}"\n').get("prefix_cache.max_age").value == value
    for value in ("on", "0", "-1s", "NaN", "2d"):
        with pytest.raises(UsageError, match="max_age"):
            load(tmp_path, f'[prefix_cache]\nmax_age="{value}"\n')

    assert configuration.get("prefix_cache.background_batch_bytes") == Setting("", "default")
    for value in ("", "1M", "4M", "12MiB", "16M"):
        assert (
            load(tmp_path, f'[prefix_cache]\nbackground_batch_bytes="{value}"\n')
            .get("prefix_cache.background_batch_bytes")
            .value
            == value
        )
    for value in ("lots", "0", "512K", "32M", "16.5M"):
        with pytest.raises(UsageError, match="background_batch_bytes"):
            load(tmp_path, f'[prefix_cache]\nbackground_batch_bytes="{value}"\n')


def test_recipe_supplies_concurrency_when_the_file_is_silent(tmp_path):
    configuration = load(tmp_path, "[server]\nport = 8001\n")
    assert configuration.max_concurrency("qwen3.8-flash", 4) == Setting(4, "recipe")


def test_compiler_worker_flag_overrides_configured_host_budget(tmp_path):
    base = RecipeParameters()
    ctx = ParameterContext(root=base, defaults=base)
    config = load(tmp_path, "[preparation]\ncompile_workers = 24\n")
    assert base.resolve(SimpleNamespace(), config, "m", ctx).compile_workers == 24
    assert base.resolve(SimpleNamespace(compile_workers=32), config, "m", ctx).compile_workers == 32
    assert base.resolve(SimpleNamespace(), load(tmp_path, ""), "m", ctx).compile_workers is None
    with pytest.raises(UsageError, match="positive integer"):
        base.resolve(SimpleNamespace(compile_workers=0), config, "m", ctx)
    resolved_neg = base.resolve(SimpleNamespace(compile_workers=-1), config, "m", ctx)
    with pytest.raises(UsageError, match="positive integer"):
        resolved_neg.validate(ctx)
    with pytest.raises(UsageError, match="at least 1"):
        load(tmp_path, "[preparation]\ncompile_workers = 0\n")


@pytest.mark.parametrize("text", [
    '[preparation]\nforce_moe_decode_a16 = true\n',
    '[defaults]\nimage_concurrency = 4\n',
    '[defaults]\nspeculative_token_capacity = 32\n',
    '[defaults]\nspeculative_graph_budget = 64\n',
    '[defaults]\nspeculative_method = "dflash2"\n',
    '[models."demo"]\nimage_concurrency = 2\n',
    '[models."demo"]\nspeculative_token_capacity = 32\n',
    '[models."demo"]\nspeculative_graph_budget = 32\n',
    '[models."demo"]\nspeculative_method = "mtp"\n',
])
def test_export_recipe_parameter_keys_are_rejected_in_config_toml(tmp_path, text):
    with pytest.raises(UsageError, match="unknown key"):
        load(tmp_path, text)


@pytest.mark.parametrize("text, message", [
    ("[memory]\nfraction = 0.9\n", "unknown key fraction"),
    ("[engine]\npages = 4\n", "unknown section"),
    ("[server]\nport = \"8000\"\n", "port in .* must be int"),
    ("[server]\nport = 70000\n", "1 through 65535"),
    ("[server]\nadvertise = \"off\"\n", "advertise in .* must be bool"),
    ("[server]\nadvertise = 0\n", "advertise in .* must be bool"),
    ("[server]\nthinking_token_budget = 0\n", "positive 32-bit integer"),
    ("[server]\nthinking_token_budget = -1\n", "positive 32-bit integer"),
    ("[server]\nthinking_token_budget = 4294967296\n", "positive 32-bit integer"),
    ("[server]\nthinking_token_budget = 1.5\n", "must be int"),
    ("[server]\nthinking_token_budget = true\n", "must be int"),
    ("[server]\nthinking_token_budget = \"1536\"\n", "must be int"),
    ("[defaults]\nmax_concurrency = true\n", "must be int"),
    ("[defaults]\nmax_concurrency = 0\n", "at least 1"),
    ("[memory]\nconversation_cache = 16\n", "unknown key conversation_cache"),
    ("[memory]\nreserve = \"lots\"\n", "memory size"),
    ("[memory]\nreserve = 16\n", "must be str"),
    ("[models.\"qwen3.8-flash\"]\ncontext = 4096\n", "unknown key context"),
    ("server = 3\n", "must be a table"),
    ("[server\n", "config.toml"),
    ("[roce]\ntraffic_class = 256\n", "0 through 255"),
    ("[roce]\ntraffic_class = -1\n", "0 through 255"),
    ("[roce]\ntraffic_class = \"106\"\n", "traffic_class in .* must be int"),
    ("[roce]\ndevices = \"rocep1s0f1\"\n", "devices in .* must be list"),
    ("[roce]\ndevices = [\"\"]\n", "not an RDMA device name"),
    ("[roce]\ndevices = [\"../rocep1s0f1\"]\n", "not an RDMA device name"),
    ("[roce]\ndevices = [3]\n", "not an RDMA device name"),
    ("[roce]\ndevices = [\"rocep1s0f1\", \"rocep1s0f1\"]\n", "names rocep1s0f1 twice"),
    ("[roce]\ndevices = [\"a\", \"b\", \"c\", \"d\", \"e\"]\n", "at most 4"),
    ("[roce]\ndevice = [\"rocep1s0f1\"]\n", "unknown key device"),
])
def test_invalid_files_are_usage_errors(tmp_path, text, message):
    with pytest.raises(UsageError, match=message):
        load(tmp_path, text)


@pytest.mark.parametrize("text, expected", [
    ("0", 0), ("4096", 4096), ("16G", 16 << 30), ("16g", 16 << 30), ("1.5G", 3 << 29), ("512M", 512 << 20),
    ("8 GiB", 8 << 30), ("2T", 2 << 40), ("64K", 64 << 10),
])
def test_sizes_use_binary_units(text, expected):
    assert parse_size(text) == expected


@pytest.mark.parametrize("text", ["", "G", "-1G", "16X", "1e3"])
def test_malformed_sizes_are_usage_errors(text):
    with pytest.raises(UsageError):
        parse_size(text)


def test_shard_size_is_not_a_publishing_setting(tmp_path):
    with pytest.raises(UsageError, match='unknown key.*shard_size'):
        load(tmp_path, '[publishing]\nshard_size = "2G"\n')


@pytest.mark.parametrize("effort", ["off", "default", "audit"])
def test_autotune_effort_configuration_and_flag_precedence(tmp_path, effort):
    base = RecipeParameters()
    ctx = ParameterContext(root=base, defaults=base)
    assert base.resolve(SimpleNamespace(), load(tmp_path, ""), "m", ctx).autotune_effort == "default"
    config = load(tmp_path, f'[preparation]\nautotune_effort = "{effort}"\n')
    assert base.resolve(SimpleNamespace(), config, "m", ctx).autotune_effort == effort
    assert base.resolve(SimpleNamespace(autotune_effort="off"), config, "m", ctx).autotune_effort == "off"
    assert base.resolve(SimpleNamespace(autotune_effort="audit"), config, "m", ctx).autotune_effort == "audit"
    for legacy in ("exhaustive", "medium", "max"):
        with pytest.raises(UsageError, match="autotune_effort"):
            load(tmp_path, f'[preparation]\nautotune_effort = "{legacy}"\n')


@pytest.mark.parametrize("value", ["on", "off", "0", "90s", "1.5m", "20ms", "2h", "0.001"])
def test_shutdown_drain_configuration(tmp_path, value):
    config = load(tmp_path, f'[prefix_cache]\ndrain_on_shutdown = "{value}"\n')
    assert config.get("prefix_cache.drain_on_shutdown").value == value
    assert config.get("prefix_cache.drain_on_shutdown", "off").value == "off"


@pytest.mark.parametrize("value", ["-1", "NaN", "inf", "1e30h", "later", "0s"])
def test_invalid_shutdown_drain_configuration(tmp_path, value):
    with pytest.raises(UsageError, match="drain_on_shutdown"):
        load(tmp_path, f'[prefix_cache]\ndrain_on_shutdown = "{value}"\n')


@pytest.mark.parametrize("value", [0, 0.05, 1])
def test_checkpoint_extra_work_fraction_configuration(tmp_path, value):
    key = "server.scheduler_checkpoint_extra_work_fraction"
    configuration = load(tmp_path, f"[server]\nscheduler_checkpoint_extra_work_fraction = {value}\n")
    assert configuration.get(key) == Setting(value, "[server]")
    assert configuration.get(key, 0) == Setting(0, "flag")


@pytest.mark.parametrize("value", ["-0.01", "1.01", "nan", "inf", "true", '\"0.05\"'])
def test_checkpoint_extra_work_fraction_rejects_invalid_configuration(tmp_path, value):
    with pytest.raises(UsageError, match="scheduler_checkpoint_extra_work_fraction"):
        load(tmp_path, f"[server]\nscheduler_checkpoint_extra_work_fraction = {value}\n")


@pytest.mark.parametrize("key", ["pool_vram", "pool_ram"])
@pytest.mark.parametrize("value", ["", "  ", "0", "0G", "0.0", "12G", "-8G", "-0KiB", "0.25", "1", "1.0", "1.5GiB", "0.001K"])
def test_pool_memory_limits_accept_valid_values(tmp_path, key, value):
    config = load(tmp_path, f'[memory]\n{key} = "{value}"\n')
    assert config.get(f"memory.{key}") == Setting(value, "[memory]")


@pytest.mark.parametrize("key", ["pool_vram", "pool_ram"])
@pytest.mark.parametrize("value", ["-0.5", "-0", "1.1", "30", "NaN", "inf", "1e-1", "--2G", "2P", "18446744073709551616T", "lots"])
def test_pool_memory_limits_reject_invalid_values(tmp_path, key, value):
    with pytest.raises(UsageError, match=f"memory {key}"):
        load(tmp_path, f'[memory]\n{key} = "{value}"\n')


@pytest.mark.parametrize("key", ["pool_vram", "pool_ram"])
@pytest.mark.parametrize("literal", ["12", "0.5", "true"])
def test_pool_memory_limits_require_string_values(tmp_path, key, literal):
    with pytest.raises(UsageError, match=f"{key} in .* must be str"):
        load(tmp_path, f"[memory]\n{key} = {literal}\n")


@pytest.mark.parametrize("value", ["", "  ", "off", "OFF", "auto", "ram", "512k", "2M", "250000"])
def test_kv_cache_extend_accepts_valid_values(tmp_path, value):
    config = load(tmp_path, f'[memory]\nkv_cache_extend = "{value}"\n')
    assert config.get("memory.kv_cache_extend") == Setting(value, "[memory]")


@pytest.mark.parametrize("value", ["0", "0M", "-1M", "1.5M", "2G", "disk", "k", "M", "99999999999999999999M"])
def test_kv_cache_extend_rejects_invalid_values(tmp_path, value):
    with pytest.raises(UsageError, match="memory kv_cache_extend"):
        load(tmp_path, f'[memory]\nkv_cache_extend = "{value}"\n')


def _parse_rust_configuration_schema(rust_source: str) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Extract section fields and serde aliases declared by `flare::configuration::Configuration`."""
    import re

    structs: dict[str, list[tuple[str, str, list[str]]]] = {}
    for match in re.finditer(r"pub struct (\w+)\s*\{([^}]*)\}", rust_source, re.DOTALL):
        name, body = match.group(1), match.group(2)
        fields: list[tuple[str, str, list[str]]] = []
        pending_aliases: list[str] = []
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("//"):
                continue
            alias_matches = re.findall(r'alias\s*=\s*"([^"]+)"', line)
            if alias_matches:
                pending_aliases.extend(alias_matches)
                continue
            field_match = re.match(r"pub\s+(\w+)\s*:\s*(.+?)\s*,?$", line)
            if field_match:
                fields.append((field_match.group(1), field_match.group(2).strip(), pending_aliases))
                pending_aliases = []
        structs[name] = fields

    sections: dict[str, set[str]] = {}
    aliases: dict[str, set[str]] = {}
    for section, ty, _ in structs["Configuration"]:
        struct_name = ty.split(",")[-1].strip().rstrip(">") if "<" in ty else ty
        sections[section] = {field for field, _, _ in structs[struct_name]}
        section_aliases = {alias for _, _, field_aliases in structs[struct_name] for alias in field_aliases}
        if section_aliases:
            aliases[section] = section_aliases
    return sections, aliases


def test_python_config_schema_matches_rust_configuration(tmp_path):
    from pathlib import Path
    from ignition.cli import config as py_config

    rust_path = Path(__file__).resolve().parents[2] / "flare" / "src" / "configuration.rs"
    assert rust_path.is_file()
    rust_sections, rust_aliases = _parse_rust_configuration_schema(rust_path.read_text())
    assert rust_sections, "expected non-empty Rust Configuration schema"

    for section, fields in rust_sections.items():
        if section == "models":
            assert fields <= set(py_config._MODEL_KEYS), f"missing [models.*] keys: {fields - set(py_config._MODEL_KEYS)}"
        else:
            assert section in py_config._SECTIONS, f"missing Rust section [{section}] in ignition/cli/config.py"
            missing = fields - set(py_config._SECTIONS[section])
            assert not missing, f"missing keys in [{section}]: {sorted(missing)}"

    # Exercise `Configuration.load` against TOML files covering every Rust field,
    # splitting mutually exclusive pairs into separate loads.
    sample_values: dict[tuple[str, str], str] = {
        ("server", "host"): '"127.0.0.1"',
        ("server", "port"): "9001",
        ("server", "api_key"): '"secret"',
        ("server", "api_key_file"): '"/tmp/flare-api.key"',
        ("server", "advertise"): "false",
        ("server", "thinking_token_budget"): "1024",
        ("server", "scheduler_policy"): '"throughput"',
        ("server", "scheduler_checkpoint_extra_work_fraction"): "0.1",
        ("server", "sleep_on_idle"): '"5m"',
        ("server", "sleep_on_idle_level"): '"auto"',
        ("server", "wake_on_request"): "true",
        ("defaults", "max_concurrency"): "4",
        ("defaults", "embedding_table_storage"): '"auto"',
        ("models", "max_concurrency"): "2",
        ("models", "served_model_name"): '"demo-served"',
        ("models", "embedding_table_storage"): '"hybrid"',
        ("memory", "reserve"): '"4G"',
        ("memory", "limit"): '"48G"',
        ("memory", "kv_cache_limit"): '"auto"',
        ("memory", "pool_vram"): '"12G"',
        ("memory", "pool_ram"): '"-16G"',
        ("memory", "kv_cache_extend"): '"auto"',
        ("prefix_cache", "memory"): '"2G"',
        ("prefix_cache", "background_batch_bytes"): '"8M"',
        ("prefix_cache", "disk_limit"): '"10G"',
        ("prefix_cache", "drain_on_shutdown"): '"30s"',
        ("prefix_cache", "max_age"): '"2h"',
        ("prefix_cache", "compression"): '"cpu"',
        ("prefix_cache", "pool"): '"tls:127.0.0.1:9443"',
        ("prefix_cache", "pool_ca"): '"/tmp/ca.pem"',
        ("paths", "core_cache"): '"/tmp/cores"',
        ("paths", "prefix_cache"): '"/tmp/prefix"',
        ("paths", "hub_cache"): '"/tmp/hub"',
        ("paths", "video_dir"): '"/tmp/videos"',
        ("paths", "audio_voices_dir"): '"/tmp/voices"',
        ("roce", "devices"): '["rocep1s0f1", "roceP2p1s0f1"]',
        ("roce", "traffic_class"): "106",
        ("preparation", "checkout"): '"/tmp/recipes"',
    }
    rust_pairs = {(section, field) for section, fields in rust_sections.items() for field in fields}
    assert set(sample_values) == rust_pairs, (
        f"update parity test sample_values to match flare/src/configuration.rs: "
        f"missing={sorted(rust_pairs - set(sample_values))}, extra={sorted(set(sample_values) - rust_pairs)}"
    )

    exclusive_overlay = {("server", "api_key_file"), ("memory", "limit")}
    lines: list[str] = []
    for section, fields in rust_sections.items():
        header = '[models."demo"]' if section == "models" else f"[{section}]"
        lines.append(header)
        for field in sorted(fields):
            if (section, field) in exclusive_overlay:
                continue
            lines.append(f"{field} = {sample_values[(section, field)]}")
        lines.append("")
    loaded = load(tmp_path, "\n".join(lines))
    assert loaded.get("memory.pool_vram") == Setting("12G", "[memory]")
    assert loaded.get("memory.pool_ram") == Setting("-16G", "[memory]")
    assert loaded.get("memory.kv_cache_extend") == Setting("auto", "[memory]")
    assert loaded.get("memory.kv_cache_limit") == Setting("auto", "[memory]")
    assert loaded.get("server.scheduler_policy") == Setting("throughput", "[server]")
    assert loaded.get("defaults.embedding_table_storage") == Setting("auto", "[defaults]")
    assert loaded.get("prefix_cache.pool") == Setting("tls:127.0.0.1:9443", "[prefix_cache]")
    assert loaded.get("prefix_cache.pool_ca") == Setting("/tmp/ca.pem", "[prefix_cache]")

    overlay = load(
        tmp_path,
        '[server]\napi_key_file = "/tmp/flare-api.key"\n[memory]\nlimit = "48G"\n',
    )
    assert overlay.get("server.api_key_file") == Setting("/tmp/flare-api.key", "[server]")
    assert overlay.get("memory.limit") == Setting("48G", "[memory]")

    empty_limit = load(tmp_path, '[memory]\nlimit = ""\nreserve = "0"\n')
    assert empty_limit.get("memory.limit") == Setting("", "[memory]")
    assert empty_limit.reserve_bytes == 0

    with pytest.raises(UsageError, match="api_key and api_key_file"):
        load(tmp_path, '[server]\napi_key = "a"\napi_key_file = "/tmp/b"\n')
    with pytest.raises(UsageError, match="limit and reserve"):
        load(tmp_path, '[memory]\nlimit = "48G"\nreserve = "8G"\n')
    with pytest.raises(UsageError, match="pool_ca in \\[prefix_cache\\] requires"):
        load(tmp_path, '[prefix_cache]\npool = "unix:/tmp/selene.sock"\npool_ca = "/tmp/ca.pem"\n')

    for section, section_aliases in rust_aliases.items():
        for alias in section_aliases:
            assert section == "paths" and alias == "package_cache"
            aliased = load(tmp_path, f'[{section}]\n{alias} = "/tmp/legacy-cores"\n')
            assert aliased.get("paths.core_cache") == Setting("/tmp/legacy-cores", "[paths]")


def test_roce_selection_defaults_to_every_device_and_best_effort_traffic(tmp_path):
    configuration = load(tmp_path, "")
    assert configuration.get("roce.devices") == Setting((), "default")
    assert configuration.get("roce.traffic_class") == Setting(0, "default")
    configuration = load(tmp_path, '[roce]\ndevices = ["rocep1s0f1", "roceP2p1s0f1"]\ntraffic_class = 106\n')
    assert configuration.get("roce.devices") == Setting(["rocep1s0f1", "roceP2p1s0f1"], "[roce]")
    assert configuration.get("roce.traffic_class") == Setting(106, "[roce]")
