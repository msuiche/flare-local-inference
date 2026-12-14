# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Describe preparation inputs and named views of stored weights without copying payloads.

The catalog describes prepared layouts, not checkpoint tensors. Reading it does
not instantiate Python objects or establish that a recipe can rebuild from it.

Recipes declare semantic weight groups explicitly with `declare_weights`. The
declaration states which container fields hold layers, which groups are tuning
selected, and which views are aliases. Object traversal only enumerates the
resulting views; it never decides immutability, grouping, or alias identity from
object paths or pointer values. Tensors under types without a declared
classification are reported as unavailable instead of being treated as weights.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from types import MappingProxyType
import math
import re
import weakref

from . import runtime_core_pb2 as proto

STABLE = 'stable'
TUNED = 'tuned'

# Field allowlists for external weight container types, keyed by exact type.
# Entries name the fields that carry stored weight bytes; a listed type is never
# traversed through any other field, so runtime buffers of that type stay
# unclassified and end up in the initial-state payload.
CONTAINER_FIELDS: dict[str, tuple[str, ...]] = {}
CONTAINER_TUNED: dict[str, frozenset[str]] = {}
# Per-module-type fields that hold stored bytes. Module parameters are always
# included; buffers are only included for types declared here, so rotary tables,
# masks, and other derived constants never become weight owners.
MODULE_BUFFER_FIELDS: dict[str, frozenset[str]] = {}


def declare_container_fields(type_key, field_names, *, tuned=()):
    """Declare the weight-bearing fields of an external container type."""
    if not isinstance(type_key, str) or not type_key:
        raise ValueError('declared container types need a module-qualified name')
    CONTAINER_FIELDS[type_key] = tuple(field_names)
    CONTAINER_TUNED[type_key] = frozenset(tuned)


def weight_container(field_names, *, tuned=()):
    """Register the weight-bearing fields of a container class at definition time."""
    names = tuple(field_names)

    def decorator(cls):
        if is_dataclass(cls):
            defined = {item.name for item in fields(cls)}
            absent = [name for name in names if name not in defined]
            if absent:
                raise ValueError(
                    f'{cls.__module__}.{cls.__qualname__}: unknown declared weight fields {absent}'
                )
        declare_container_fields(f'{cls.__module__}.{cls.__qualname__}', names, tuned=tuned)
        return cls

    return decorator


def declare_module_buffers(type_key, fields):
    """Declare which module buffers of one type hold stored bytes."""
    if not isinstance(type_key, str) or not type_key:
        raise ValueError('declared module types need a module-qualified name')
    MODULE_BUFFER_FIELDS[type_key] = frozenset(fields)


@dataclass(frozen=True)
class PartitionPart:
    """One byte-geometry slice belonging to an LCM shard inside a tensor view."""

    shard_index: int
    byte_offset: int
    outer_rows: int
    outer_stride_bytes: int
    atom_row_bytes: int
    inner_count: int = 1
    inner_stride_bytes: int = 0

    def __post_init__(self):
        if type(self.shard_index) is not int or self.shard_index < 0:
            raise ValueError('partition part shard_index must be a nonnegative integer')
        if type(self.byte_offset) is not int or self.byte_offset < 0:
            raise ValueError('partition part byte_offset must be a nonnegative integer')
        if type(self.outer_rows) is not int or self.outer_rows <= 0:
            raise ValueError('partition part outer_rows must be a positive integer')
        if type(self.atom_row_bytes) is not int or self.atom_row_bytes <= 0:
            raise ValueError('partition part atom_row_bytes must be a positive integer')
        if type(self.inner_count) is not int or self.inner_count <= 0:
            raise ValueError('partition part inner_count must be a positive integer')
        if type(self.inner_stride_bytes) is not int or self.inner_stride_bytes < 0:
            raise ValueError('partition part inner_stride_bytes must be a nonnegative integer')
        if self.inner_count == 1:
            if self.inner_stride_bytes != 0:
                raise ValueError('partition part inner_stride_bytes must be 0 when inner_count is 1')
            inner_span = self.atom_row_bytes
        else:
            if self.inner_stride_bytes < self.atom_row_bytes:
                raise ValueError('partition part inner_stride_bytes must be >= atom_row_bytes')
            inner_span = (self.inner_count - 1) * self.inner_stride_bytes + self.atom_row_bytes
        if type(self.outer_stride_bytes) is not int or self.outer_stride_bytes < inner_span:
            raise ValueError('partition part outer_stride_bytes must cover its inner span')

    def to_dict(self) -> dict:
        return {
            'shard_index': self.shard_index,
            'byte_offset': self.byte_offset,
            'outer_rows': self.outer_rows,
            'outer_stride_bytes': self.outer_stride_bytes,
            'atom_row_bytes': self.atom_row_bytes,
            'inner_count': self.inner_count,
            'inner_stride_bytes': self.inner_stride_bytes,
        }


@dataclass(frozen=True)
class Replicated:
    """Tensor bytes are expected to match across all deployments and ranks."""

    def to_dict(self) -> dict:
        return {'kind': 'replicated'}


@dataclass(frozen=True)
class Opaque:
    """Tensor bytes are deployment- or rank-specific with no cross-TP slicing."""

    def to_dict(self) -> dict:
        return {'kind': 'opaque'}


@dataclass(frozen=True)
class Partitioned:
    """Tensor bytes assemble from LCM shard atoms described by byte geometry."""

    lcm_shards: int
    parts: tuple[PartitionPart, ...]

    def __post_init__(self):
        if type(self.lcm_shards) is not int or self.lcm_shards <= 0:
            raise ValueError('partitioned spec lcm_shards must be a positive integer')
        parts = tuple(self.parts)
        if not parts or any(not isinstance(part, PartitionPart) for part in parts):
            raise ValueError('partitioned spec requires at least one PartitionPart')
        for part in parts:
            if part.shard_index >= self.lcm_shards:
                raise ValueError(
                    f'partition part shard_index {part.shard_index} exceeds lcm_shards {self.lcm_shards}'
                )
        object.__setattr__(self, 'parts', parts)

    def to_dict(self) -> dict:
        return {
            'kind': 'partitioned',
            'lcm_shards': self.lcm_shards,
            'parts': [part.to_dict() for part in self.parts],
        }


_PARTITIONS: dict[int, dict] = {}


def _drop_partition(key: int) -> None:
    _PARTITIONS.pop(key, None)


def annotate_partition(tensor, spec: Replicated | Partitioned | Opaque):
    """Attach a generic LCM partition descriptor to a live tensor without retaining it."""
    if not isinstance(spec, (Replicated, Partitioned, Opaque)):
        raise TypeError('partition spec must be Replicated, Partitioned, or Opaque')
    key = id(tensor)
    fingerprint = (
        tensor.data_ptr(),
        tensor.numel(),
        tensor.element_size(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
    )
    _PARTITIONS[key] = {
        'reference': weakref.ref(tensor, lambda _ref, k=key: _drop_partition(k)),
        'fingerprint': fingerprint,
        'spec': spec,
    }
    return tensor


def lookup_partition(tensor) -> Replicated | Partitioned | Opaque | None:
    """Return the partition descriptor attached to `tensor`, or None when unannotated."""
    entry = _PARTITIONS.get(id(tensor))
    if entry is None:
        return None
    owner = entry['reference']()
    if owner is not tensor:
        _drop_partition(id(tensor))
        return None
    fingerprint = (
        tensor.data_ptr(),
        tensor.numel(),
        tensor.element_size(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
    )
    if entry['fingerprint'] != fingerprint:
        raise ValueError(
            "tensor storage or layout changed after annotate_partition: "
            f"expected fingerprint {entry['fingerprint']} for {entry['spec']!r}, "
            f"got {fingerprint}"
        )
    return entry['spec']


def partition_dim0(tensor, lcm_shards: int, shard_indices: Sequence[int]) -> Partitioned:
    """Build a contiguous dim-0 partition descriptor across `shard_indices`."""
    indices = tuple(int(index) for index in shard_indices)
    if not indices:
        raise ValueError('partition_dim0 requires at least one shard index')
    if tensor.ndim < 1 or not tensor.is_contiguous():
        raise ValueError('partition_dim0 requires a contiguous tensor with at least one axis')
    total_bytes = tensor.numel() * tensor.element_size()
    if tensor.shape[0] % len(indices) != 0 or total_bytes % len(indices) != 0:
        raise ValueError(
            f'dim-0 extent {tensor.shape[0]} is not divisible by {len(indices)} shard indices'
        )
    part_bytes = total_bytes // len(indices)
    return Partitioned(
        lcm_shards=lcm_shards,
        parts=tuple(
            PartitionPart(
                shard_index=shard,
                byte_offset=pos * part_bytes,
                outer_rows=1,
                outer_stride_bytes=part_bytes,
                atom_row_bytes=part_bytes,
            )
            for pos, shard in enumerate(indices)
        ),
    )


def partition_dim1(tensor, lcm_shards: int, shard_indices: Sequence[int]) -> Partitioned:
    """Build a contiguous dim-1 column-sharded partition descriptor across `shard_indices`."""
    indices = tuple(int(index) for index in shard_indices)
    if not indices:
        raise ValueError('partition_dim1 requires at least one shard index')
    if tensor.ndim < 2 or not tensor.is_contiguous():
        raise ValueError('partition_dim1 requires a contiguous tensor with at least two axes')
    if tensor.shape[1] % len(indices) != 0:
        raise ValueError(
            f'dim-1 extent {tensor.shape[1]} is not divisible by {len(indices)} shard indices'
        )
    outer_rows = int(tensor.shape[0])
    # Contiguity does not constrain the leading stride of a single row.
    row_bytes = math.prod(tensor.shape[1:]) * tensor.element_size()
    atom_row_bytes = row_bytes // len(indices)
    return Partitioned(
        lcm_shards=lcm_shards,
        parts=tuple(
            PartitionPart(
                shard_index=shard,
                byte_offset=pos * atom_row_bytes,
                outer_rows=outer_rows,
                outer_stride_bytes=row_bytes,
                atom_row_bytes=atom_row_bytes,
            )
            for pos, shard in enumerate(indices)
        ),
    )


@dataclass(frozen=True)
class WeightDeclaration:
    """Explicit semantic weight declaration supplied by a recipe."""

    roots: Mapping[str, object]
    # `(path, group)` pairs; a path may name a root or a dotted field/attribute path.
    components: tuple[tuple[str, str], ...]
    layer_fields: tuple[str, ...] = ('layers',)
    tuned_groups: tuple[str, ...] = ()
    aliases: tuple[tuple[str, str], ...] = ()


def declare_weights(roots, *, components, layers=('layers',), tuned=(), aliases=()):
    """Declare the semantic grouping of a recipe's prepared weight objects.

    `components` names the root fields that hold stored weight bytes; other
    fields of the same objects stay unclassified. A name equal to a root keeps
    that whole root in one component group.
    """
    if roots is None:
        raise ValueError('weight declarations require a weight object')
    if not isinstance(roots, Mapping):
        roots = {'weights': roots}
    if not roots:
        raise ValueError('weight declarations require at least one root')
    if not components:
        raise ValueError('weight declarations require declared components')
    if isinstance(components, Mapping):
        entries = tuple((str(path), str(group)) for path, group in components.items())
    else:
        entries = tuple((str(name), str(name)) for name in components)
    return WeightDeclaration(roots=MappingProxyType(dict(roots)), components=entries,
        layer_fields=tuple(layers), tuned_groups=tuple(tuned), aliases=tuple(aliases))


def _type_key(value):
    kind = type(value)
    return f'{kind.__module__}.{kind.__qualname__}'


def _storage(group, declaration):
    return TUNED if group in declaration.tuned_groups else STABLE


def declared_views(declaration):
    """Enumerate declared weight views into layer or misc groups, retaining storage class."""
    import torch

    disabled = (-1,)

    def walk(value, name, owner, group, storage, ancestors):
        if isinstance(value, torch.Tensor):
            payload_group = group if re.fullmatch(r"layer-[0-9]+", group) else "misc"
            yield name, owner, value, payload_group, storage
            return
        if value is None or id(value) in ancestors:
            return
        ancestry = ancestors | {id(value)}
        key = _type_key(value)
        child_storage = {}
        if key in CONTAINER_FIELDS:
            owner = key
            tuned = CONTAINER_TUNED.get(key, frozenset())
            children = [(f'.{field}', getattr(value, field)) for field in CONTAINER_FIELDS[key]]
            child_storage = {f'.{field}': TUNED if field in tuned else storage
                             for field in CONTAINER_FIELDS[key]}
        elif isinstance(value, Mapping):
            children = [(f'[{k!r}]', child) for k, child in value.items()
                        if isinstance(k, (str, int))]
        elif isinstance(value, (tuple, list)):
            children = [(f'[{index}]', child) for index, child in enumerate(value)]
        elif isinstance(value, torch.nn.Module):
            owner = key
            buffers = MODULE_BUFFER_FIELDS.get(key, frozenset())
            children = [(f'.{k}', child) for k, child in value._parameters.items()]
            children += [(f'.{k}', value._buffers[k]) for k in sorted(buffers) if k in value._buffers]
            children += [(f'.{k}', child) for k, child in value._modules.items()]
        elif is_dataclass(value) and not isinstance(value, type):
            owner = key
            children = [(f'.{field.name}', getattr(value, field.name)) for field in fields(value)]
        else:
            return
        for suffix, child in children:
            yield from walk(child, name + suffix, owner, group,
                            child_storage.get(suffix, storage), ancestry)

    def resolve(value, path):
        for segment in path.split('.'):
            if isinstance(value, Mapping):
                if segment not in value:
                    raise KeyError(path)
                value = value[segment]
            elif isinstance(value, (torch.nn.Module,)) or is_dataclass(value):
                value = getattr(value, segment)
            else:
                raise AttributeError(path)
        return value

    components = dict(declaration.components)
    for root, value in sorted(declaration.roots.items()):
        if root in components:
            yield from walk(value, root, '', components[root],
                            _storage(components[root], declaration), frozenset())
            continue
        members = _members(value)
        prefix = root + '.'
        for suffix, child in members:
            path = root + suffix
            relative = path[len(prefix):] if path.startswith(prefix) else path
            field = suffix.rsplit('.', 1)[-1].partition('[')[0]
            group = components.get(path)
            if group is None:
                group = components.get(relative, components.get(field))
            if group is not None:
                yield from walk(child, path, '', group,
                                _storage(group, declaration), frozenset())
                continue
            for declared, declared_group in components.items():
                if not declared.startswith(relative + '.'):
                    continue
                try:
                    selected = resolve(child, declared[len(relative) + 1:])
                except (KeyError, AttributeError) as error:
                    raise ValueError(
                        f'declared weight component {declared!r} does not resolve') from error
                yield from walk(selected, f'{root}.{declared}', '', declared_group,
                                _storage(declared_group, declaration), frozenset())

    for root, value in sorted(declaration.roots.items()):
        if root in components:
            continue
        for declared in declaration.layer_fields:
            try:
                layers = resolve(value, declared)
            except (KeyError, AttributeError):
                continue
            if not isinstance(layers, (tuple, list, torch.nn.ModuleList)):
                continue
            for index, layer in enumerate(layers):
                group = f'layer-{index:03d}'
                yield from walk(layer, f'{root}.{declared}[{index}]', '', group,
                                _storage(group, declaration), frozenset())


def _members(value):
    import torch

    if isinstance(value, Mapping):
        return [(f'[{key!r}]', child) for key, child in value.items() if isinstance(key, (str, int))]
    if isinstance(value, (tuple, list)):
        return [(f'[{index}]', child) for index, child in enumerate(value)]
    if isinstance(value, torch.nn.Module):
        return [(f'.{key}', child) for group in (value._parameters, value._buffers, value._modules)
                for key, child in group.items()]
    return [(f'.{field.name}', getattr(value, field.name)) for field in fields(value)]


def reproduction_arguments(model, plan, *, compiled_forwards=None, multi_host=None, prog=None):
    """Build canonical `<prog> export` arguments reproducing `plan` without host-local paths."""
    from dataclasses import replace
    from pathlib import Path
    from ignition.parameters import ParameterContext
    from ignition.registry import current_prog

    if model.directory is not None:
        target = Path(model.directory).name
    elif plan.checkpoint.revision:
        target = f'{plan.checkpoint.repository}@{plan.checkpoint.revision}'
    else:
        target = plan.checkpoint.repository
    params = plan.parameters
    updates = {}
    if compiled_forwards is not None:
        updates['compiled_forwards'] = bool(compiled_forwards)
    if multi_host is not None:
        updates['multi_host'] = bool(multi_host)
    if params.tensor_parallel is None:
        updates['tensor_parallel'] = plan.world_size
    if updates:
        params = replace(params, **updates)
    context = ParameterContext(
        recipe=plan.recipe,
        checkpoint=plan.checkpoint,
        root=params,
        defaults=plan.recipe.parameters,
        gpus=plan.gpus,
        world_size=plan.world_size,
    )
    program = current_prog() if prog is None else prog
    return [program, 'export', target, *params.reproduction_args(context)]


SCOPE_DEPLOYMENT = 'PREPARATION_PARAMETER_SCOPE_DEPLOYMENT'
SCOPE_COMBINE = 'PREPARATION_PARAMETER_SCOPE_COMBINE'
SCOPE_TARGET_WEIGHT = 'PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT'
SCOPE_DRAFT_WEIGHT = 'PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT'


def _preparation_value(value):
    if isinstance(value, bool):
        return {'bool_value': value}
    if isinstance(value, int):
        return {'uint_value': value} if value >= 0 else {'int_value': value}
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError('preparation parameter float value must be finite')
        return {'float_value': value}
    if isinstance(value, str):
        return {'string_value': value}
    if isinstance(value, (list, tuple)):
        return {'list_value': {'values': [_preparation_value(item) for item in value]}}
    raise TypeError(f'unsupported preparation parameter value type: {type(value).__name__}')


def from_plan(model, plan, *, compiled_forwards=None, multi_host=None, prog=None):
    """Build a `PreparationManifest` exclusively from `plan.parameters` and checkpoint provenance."""
    from dataclasses import replace
    from ignition.parameters import ParameterContext, ParameterScope
    from .source_identity import source_identity

    params = plan.parameters
    updates = {}
    if compiled_forwards is not None:
        updates['compiled_forwards'] = bool(compiled_forwards)
    if multi_host is not None:
        updates['multi_host'] = bool(multi_host)
    if params.tensor_parallel is None:
        updates['tensor_parallel'] = plan.world_size
    if updates:
        params = replace(params, **updates)

    context = ParameterContext(
        recipe=plan.recipe,
        checkpoint=plan.checkpoint,
        root=params,
        defaults=plan.recipe.parameters,
        gpus=plan.gpus,
        world_size=plan.world_size,
    )
    entries: dict[str, tuple[str, object]] = {}
    for key, scope, value in params.manifest_parameters(context):
        if scope is ParameterScope.NONE or value is None:
            continue
        scope_name = scope.value if isinstance(scope, ParameterScope) else scope
        if key in entries:
            raise ValueError(f'duplicate preparation parameter key {key!r}')
        entries[key] = (scope_name, value)

    parameters = [
        {'key': key, 'scope': scope, 'value': _preparation_value(value)}
        for key, (scope, value) in sorted(entries.items())
    ]
    return {
        'version': 1,
        'recipe': plan.recipe.name,
        'source_identity': source_identity(),
        'checkpoint_repository': plan.checkpoint.repository,
        'checkpoint_revision': plan.checkpoint.revision if model.directory is None else '',
        'local_checkpoint': model.directory is not None,
        'reproduction_args': reproduction_arguments(
            model, plan, compiled_forwards=params.compiled_forwards, multi_host=params.multi_host,
            prog=prog,
        ),
        'parameters': parameters,
    }


def weight_views(roots):
    """Walk named weight owners without evaluating properties, closures, or module code.

    Paths identify fields within the recorded source identity. Aliased tensors keep
    each field name; cycles in container ownership do not recurse indefinitely.
    """
    import torch
    from .source_identity import is_prepared_object_module

    def walk(value, name, owner, ancestors):
        if isinstance(value, torch.Tensor):
            yield name, owner, value
            return
        if value is None or id(value) in ancestors:
            return
        ancestry = ancestors | {id(value)}
        if isinstance(value, Mapping):
            children = ((f'[{key!r}]', child) for key, child in value.items()
                        if isinstance(key, (str, int)))
        elif isinstance(value, (tuple, list)):
            children = ((f'[{index}]', child) for index, child in enumerate(value))
        elif isinstance(value, torch.nn.Module):
            owner = f'{type(value).__module__}.{type(value).__qualname__}'
            children = ((f'.{key}', child) for group in (value._parameters, value._buffers, value._modules)
                        for key, child in group.items())
        elif is_dataclass(value) and not isinstance(value, type):
            owner = f'{type(value).__module__}.{type(value).__qualname__}'
            children = ((f'.{field.name}', getattr(value, field.name)) for field in fields(value))
        elif is_prepared_object_module(type(value).__module__) and hasattr(value, '__dict__'):
            owner = f'{type(value).__module__}.{type(value).__qualname__}'
            children = ((f'.{key}', child) for key, child in vars(value).items())
        else:
            return
        for suffix, child in children:
            yield from walk(child, name + suffix, owner, ancestry)

    for name, value in sorted(roots.items()):
        yield from walk(value, name, '', set())


def usable_weight_tensor(tensor):
    """True for a view that has materialized, non-empty, non-negative strides."""
    import torch

    return (tensor.device.type != 'meta' and tensor.layout == torch.strided
            and tensor.numel() and not any(stride < 0 for stride in tensor.stride()))


def weight_payload_declaration(declaration):
    """Return the thin declaration Heliopause resolves against retained storage."""
    views = []
    for name, _owner, tensor, group, storage in declared_views(declaration):
        if not usable_weight_tensor(tensor):
            continue
        entry = dict(name=name, group=group, storage=storage,
                     element_bytes=tensor.element_size(), shape=list(tensor.shape),
                     stride=list(tensor.stride()), address=tensor.data_ptr())
        from . import provenance

        recorded = provenance.lookup(tensor)
        if recorded is not None:
            entry['sources'] = recorded['sources']
            entry['packing'] = recorded['packing']
            if recorded.get('packing_parameters') is not None:
                entry['packing_parameters'] = recorded['packing_parameters']
            entry['statistics_domain'] = recorded['statistics_domain']
        partition = lookup_partition(tensor)
        if partition is not None:
            entry['partition'] = partition.to_dict()
        views.append(entry)
    by_name = {entry['name']: entry for entry in views}
    for alias, canonical in declaration.aliases:
        if alias not in by_name:
            raise ValueError(f'declared weight alias {alias!r} is not a declared view')
        if canonical not in by_name:
            raise ValueError(f'declared weight alias target {canonical!r} is not a declared view')
        source, target = by_name[alias], by_name[canonical]
        if (source['address'], source['element_bytes'], source['shape'], source['stride']) != (
                target['address'], target['element_bytes'], target['shape'], target['stride']):
            raise ValueError(f'declared weight alias {alias!r} does not share {canonical!r} storage')
        source['alias_of'] = canonical
    return dict(version=1, views=views)


def weight_payload_request(roots):
    """Return the thin declaration Heliopause resolves, or None for legacy roots."""
    if not isinstance(roots, WeightDeclaration):
        return None
    return weight_payload_declaration(roots)


def _declared_metadata(declaration):
    import torch

    tensors, unavailable = [], []
    for name, owner, tensor, _group, _storage in declared_views(declaration):
        if not usable_weight_tensor(tensor):
            unavailable.append(name)
            continue
        extent = tensor.element_size() * (1 + sum((size - 1) * stride
            for size, stride in zip(tensor.shape, tensor.stride(), strict=True)))
        tensors.append(dict(name=name, dtype=str(tensor.dtype).removeprefix('torch.'),
            element_bytes=tensor.element_size(), shape=list(tensor.shape), stride=list(tensor.stride()),
            layout_type=owner, address=tensor.data_ptr(), extent=extent))
    return dict(version=1, tensors=tensors, unavailable=unavailable)


def rebuild_weights_metadata(roots):
    """Describe tensor views for native resolution against retained storage."""
    import torch

    if isinstance(roots, WeightDeclaration):
        return _declared_metadata(roots)

    tensors, unavailable = [], []
    for name, owner, tensor in weight_views(roots):
        if (tensor.device.type == 'meta' or tensor.layout != torch.strided or not tensor.numel()
                or any(stride < 0 for stride in tensor.stride())):
            unavailable.append(name)
            continue
        extent = tensor.element_size() * (1 + sum((size - 1) * stride
            for size, stride in zip(tensor.shape, tensor.stride(), strict=True)))
        tensors.append(dict(name=name, dtype=str(tensor.dtype).removeprefix('torch.'),
            element_bytes=tensor.element_size(), shape=list(tensor.shape), stride=list(tensor.stride()),
            layout_type=owner, address=tensor.data_ptr(), extent=extent))
    return dict(version=1, tensors=tensors, unavailable=unavailable)


def validate_weights(bundle):
    """Check catalog references before a preparation tool uses them; serving ignores this metadata."""
    if not bundle.HasField('rebuild_weights'):
        return
    catalog = bundle.rebuild_weights
    if catalog.version != 1:
        raise ValueError(f'unsupported prepared-weight catalog version {catalog.version}')
    allocations = {a.name: a for a in bundle.allocations}
    names = set()
    widths = {'bool': 1, 'uint8': 1, 'int8': 1, 'int16': 2, 'uint16': 2, 'float16': 2,
              'bfloat16': 2, 'int32': 4, 'uint32': 4, 'float32': 4, 'int64': 8, 'uint64': 8,
              'float64': 8, 'complex32': 4, 'complex64': 8, 'complex128': 16,
              'float8_e4m3fn': 1, 'float8_e5m2': 1, 'float8_e4m3fnuz': 1,
              'float8_e5m2fnuz': 1, 'float8_e8m0fnu': 1}
    for tensor in catalog.tensors:
        if (not tensor.name or tensor.name in names or not tensor.HasField('storage')
                or tensor.element_bytes != widths.get(tensor.dtype)
                or len(tensor.shape) != len(tensor.stride) or not math.prod(tensor.shape)):
            raise ValueError('invalid prepared-weight tensor description')
        names.add(tensor.name)
        extent = tensor.element_bytes * (1 + sum((size - 1) * stride
            for size, stride in zip(tensor.shape, tensor.stride, strict=True)))
        allocation = allocations.get(tensor.storage.allocation)
        if (allocation is None or allocation.HasField('sizing') or allocation.memory == proto.PEER
                or tensor.storage.offset + extent > allocation.nbytes):
            raise ValueError(f'prepared-weight tensor {tensor.name!r} exceeds fixed stored allocation')
    for name in catalog.unavailable:
        if not name or name in names:
            raise ValueError('duplicate or empty unavailable prepared-weight name')
        names.add(name)
