# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared-model ownership through core export and diagnostic execution."""

from collections.abc import Mapping
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
from types import MappingProxyType

import torch

from .execution import PreparedExecution


def _materialize_server_assets(assets: Mapping, directory: Path) -> dict:
    """Resolve frontend asset paths and stage inline text assets for Bootstrap::load.

    Helios's native bootstrap reads each verified frontend asset from an absolute file path and
    checks its declared SHA-256. Recipes that emit inline UTF-8 assets (such as
    ``annotated_template_asset``) work during core export via ``write_asset`` but must be written
    to temporary files for ``PreparedModel.start_server``. Declared ``sha256`` values are
    preserved verbatim so native verification still rejects missing or mismatched digests.
    """
    resolved = {}
    for index, (name, descriptor) in enumerate(assets.items()):
        if not isinstance(descriptor, Mapping):
            resolved[name] = descriptor
            continue
        has_path = "path" in descriptor and descriptor["path"] is not None
        has_text = "text" in descriptor and descriptor["text"] is not None
        if has_path and has_text:
            raise ValueError(f"runtime asset {name!r} requires exactly one of 'path' or 'text'")
        if has_text:
            text = descriptor["text"]
            if not isinstance(text, str):
                raise ValueError(f"runtime asset {name!r} text must be a string")
            if "offset" in descriptor or "nbytes" in descriptor:
                raise ValueError(f"inline runtime asset {name!r} cannot declare offset or nbytes")
            safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(name))
            target = (directory / f"{index}-{safe_name}.asset").resolve()
            target.write_bytes(text.encode("utf-8"))
            entry = {key: value for key, value in descriptor.items() if key != "text"}
            entry["path"] = str(target)
            resolved[name] = entry
        elif has_path and isinstance(descriptor["path"], (str, Path)):
            entry = dict(descriptor)
            raw_path = descriptor["path"]
            if isinstance(raw_path, str) and not raw_path:
                entry["path"] = raw_path
            else:
                path = Path(raw_path)
                entry["path"] = str(path if path.is_absolute() else path.absolute())
            resolved[name] = entry
        else:
            resolved[name] = dict(descriptor)
    return resolved


class PreparedModel(PreparedExecution):
    """Own frozen resources until export or diagnostic execution has finished.

    ``forwards`` maps each graph name to the callable its graph captured, compiled
    where preparation compiled it. Only Ignition's diagnostic eager execution calls
    them; it is None for recipes that do not retain them.
    """

    def __init__(self, *, server_config, memory_report, session, close_resources=(), graph_resources=(), core_data=None,
                 forwards=None, embedding_catalog=None, rebuild_weights=None,
                 benchmark_state=None, benchmark_pool=None, benchmark_requests=None, benchmark_rounds=None,
                 benchmark_prefills=None, benchmark_observers=None, **kwargs):
        super().__init__(**kwargs)
        if forwards is not None and set(forwards) != set(self.serving_graphs):
            raise ValueError("retained forwards must cover exactly the captured graphs")
        self.server_config = dict(server_config)
        prefill_chunk = self.server_config.get("prefill_chunk_size")
        for name, signature in self.signatures.items():
            if signature.kind in ("prefill", "terminal_prefill") and signature.batch_capacity >= 2:
                if prefill_chunk is None or signature.packed_token_capacity > prefill_chunk:
                    raise ValueError(
                        f"packed prefill graph {name!r} packed_token_capacity "
                        f"({signature.packed_token_capacity}) exceeds prefill_chunk_size ({prefill_chunk})"
                    )
        if self.tuned_bindings:
            contract = dict(self.server_config["model_contract"])
            contract["graphs"] = [dict(graph, tuned_bindings=[dict(buffer=value.buffer, tuning_graph=value.tuning_graph)
                for value in self.tuned_bindings.get(graph["graph"], ())]) for graph in contract["graphs"]]
            self.server_config["model_contract"] = contract
        self.memory_report = memory_report
        self.session = session
        self.core_data = core_data
        self.rebuild_weights = rebuild_weights
        self.forwards = None if forwards is None else MappingProxyType(dict(forwards))
        self.benchmark_state = None if benchmark_state is None else MappingProxyType(dict(benchmark_state))
        self.benchmark_pool = benchmark_pool
        self.benchmark_requests = benchmark_requests
        self.benchmark_rounds = None if benchmark_rounds is None else MappingProxyType(dict(benchmark_rounds))
        self.benchmark_prefills = None if benchmark_prefills is None else MappingProxyType(dict(benchmark_prefills))
        self.benchmark_observers = None if benchmark_observers is None else MappingProxyType(dict(benchmark_observers))
        self.embedding_catalog = embedding_catalog
        self.embedding_tables = self._embedding_binding = None
        from .persistent import active_core_storage

        storage = active_core_storage()
        self._close_resources = tuple(close_resources)
        if (
            self._grammar_delivery_state is not None
            and all(resource is not self._grammar_delivery_state for resource in self._close_resources)
        ):
            self._close_resources = (*self._close_resources, self._grammar_delivery_state)
        self._graph_resources = tuple(graph_resources)
        if storage is not None:
            if all(resource is not storage for resource in self._close_resources):
                self._close_resources = (*self._close_resources, storage)
            storage._persistent_model_owned = True
        self._rank_drained = False
        self.runtime = None
        self.closed = False
        self._startup_undrained = False
        self._preparation_thread = get_ident()

    def manifest(self, *, all_variants=False):
        """Expose the serving width to diagnostics and the complete catalog to export."""
        manifest = super().manifest(all_variants=all_variants)
        fixed = self.server_config.get("speculative_fixed_width")
        if fixed is not None and not all_variants:
            manifest["graphs"] = [graph for graph in manifest["graphs"]
                if graph["kind"] not in ("speculative",) or graph["token_capacity"] in (1, fixed)]
        if self._embedding_binding is not None and not all_variants:
            manifest["engram"] = self._embedding_binding
        return manifest

    def prepare_embedding_tables(self, *, descriptors=None):
        """Attach native RAM delivery before handoff; peers map the root's sealed backing."""
        if self.embedding_catalog is None:
            if descriptors is not None:
                raise ValueError("shared embedding descriptors require a table catalog")
            return None
        if self._consumed or self.closed or self.embedding_tables is not None:
            raise RuntimeError("embedding tables require an unconsumed model without an existing attachment")
        import flare_heliopause

        if not hasattr(flare_heliopause, "EmbeddingTables"):
            raise RuntimeError("resident embedding tables require rebuilding the installed Heliopause extension")
        tables = flare_heliopause.EmbeddingTables(self.embedding_catalog, descriptors=descriptors)
        binding = tables.bind(self.manifest(), self.export_events)
        self.embedding_tables, self._embedding_binding = tables, binding
        return tables

    def start_server(self, *, bind: str = "127.0.0.1:8000", template_defaults=None, peers=None, options=None):
        """Start in-process HTTP diagnostics with a qualification build of heliopause."""
        if self.persistent_workers:
            raise ValueError(
                "persistent worker requires green-context runtime control (export a core and serve with flare run)"
            )
        from .execution import reject_in_process_async_transfers

        reject_in_process_async_transfers(self.async_transfers)
        import flare_heliopause

        if not hasattr(flare_heliopause, "Server"):
            raise RuntimeError("in-process HTTP diagnostics require heliopause's qualification Cargo feature; "
                               "use ignition export followed by flare run for core-based serving")
        with self._handoff_lock:
            if self._consumed or self.closed:
                raise RuntimeError("prepared model has already been consumed or closed")
            if self.embedding_catalog is not None and self.embedding_tables is None:
                if peers is not None:
                    raise RuntimeError("tensor-parallel embedding tables must be shared before native handoff")
                self.prepare_embedding_tables()
            config = {**self.server_config, **(options or {}), "bind": bind,
                      "template_defaults": {} if template_defaults is None else template_defaults}
            manifest = self.manifest()
            with TemporaryDirectory(prefix="flare-debug-assets-") as asset_dir:
                if isinstance(config.get("assets"), Mapping):
                    config["assets"] = _materialize_server_assets(config["assets"], Path(asset_dir))
                torch.cuda.synchronize(self.device)
                try:
                    arguments = {} if peers is None else {"peer_fds": [peer.fileno() for peer in peers]}
                    server = flare_heliopause.Server(self, manifest, json.dumps(config), **arguments)
                except BaseException as error:
                    if getattr(error, "resources_retained", False):
                        self._startup_undrained = True
                        self._consumed = True
                    raise
                # Record live native ownership before leaving the TemporaryDirectory context so
                # a cleanup OSError or KeyboardInterrupt still drains the server in close().
                self.runtime = server
                self._consumed = True
            return server

    def _contract_json(self) -> str | None:
        contract = self.server_config.get("model_contract")
        return None if contract is None else json.dumps(contract)

    def start_executor(self, *, peers=None, contract_json=None):
        if contract_json is None:
            contract_json = self._contract_json()
        return super().start_executor(peers=peers, contract_json=contract_json)

    def serve_rank(self, socket, *, rank, world, contract_json=None):
        if contract_json is None:
            contract_json = self._contract_json()
        super().serve_rank(socket, rank=rank, world=world, contract_json=contract_json)
        self._rank_drained = True

    def close(self):
        with self._handoff_lock:
            self._close_locked()

    def _close_locked(self):
        if self.closed:
            return
        if get_ident() != self._preparation_thread:
            raise RuntimeError("prepared model cleanup must run on its preparation thread")
        if self._startup_undrained:
            raise RuntimeError("native startup could not confirm stream drain; prepared resources remain retained")
        shutdown_error = None
        if self.runtime is not None:
            try:
                self.runtime.close()
            except BaseException as error:
                if not self.runtime.drained:
                    raise
                shutdown_error = error
            if not self.runtime.drained:
                raise RuntimeError("native streams did not drain; prepared resources remain retained")
        elif self._consumed and not self._rank_drained:
            raise RuntimeError("externally started executor must retain this model until its own shutdown")
        from .capture import reset_captured_graphs

        reset_captured_graphs(self.graphs, drain_device=self.device)
        for resource in self._graph_resources:
            resource.close()
        self.session.close()
        for resource in self._close_resources:
            resource.close()
        self.rebuild_weights = None
        self._resources = ()
        self._buffers = MappingProxyType({})
        self._graphs = MappingProxyType({})
        self.serving_graphs = self.tuning_graphs = self.tuned_bindings = MappingProxyType({})
        self.persistent_workers = ()
        self.async_transfers = ()
        self.strided_initializers = ()
        self.deployment_id = None
        self.forwards = None
        self.benchmark_state = self.benchmark_pool = self.benchmark_requests = self.benchmark_rounds = None
        self.benchmark_prefills = None
        self.benchmark_observers = None
        self.session = None
        self._close_resources = ()
        self._graph_resources = ()
        self.runtime = None
        self._embedding_binding = self.embedding_tables = None
        self.closed = True
        if shutdown_error is not None:
            raise shutdown_error

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        try:
            self.close()
        except BaseException as error:
            if value is None:
                raise
            value.add_note(f"prepared model cleanup failed: {error!r}")

