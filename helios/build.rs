/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

fn main() {
    #[cfg(feature = "runtime-core")]
    {
        println!("cargo:rerun-if-changed=proto/runtime_core.proto");
        println!("cargo:rerun-if-changed=proto/core.proto");
        let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());
        // The execution schema is the single definition of
        // contracts, graph selection, frontend settings, and engine placement.
        let mut runtime = prost_build::Config::new();
        runtime
            .protoc_arg("--experimental_allow_proto3_optional")
            .type_attribute(".", "#[derive(serde::Serialize, serde::Deserialize)]")
            .file_descriptor_set_path(out.join("runtime_core_descriptor.bin"))
            .field_attribute(".flare.runtime.ModelIndex.preparation", "#[serde(default)]")
            .field_attribute(".flare.runtime.PreparationManifest.source_identity", "#[serde(default)]")
            .field_attribute(".flare.runtime.PreparationManifest.checkpoint_repository", "#[serde(default)]")
            .field_attribute(".flare.runtime.PreparationManifest.checkpoint_revision", "#[serde(default)]")
            .field_attribute(".flare.runtime.PreparationManifest.local_checkpoint", "#[serde(default)]")
            .field_attribute(".flare.runtime.PreparationManifest.reproduction_args", "#[serde(default)]")
            .field_attribute(".flare.runtime.PreparationManifest.parameters", "#[serde(default)]")
            .field_attribute(".flare.runtime.PreparationValueList.values", "#[serde(default)]")
            .field_attribute(".flare.runtime.RebuildSpeculation.vocabulary_parallel_sampling", "#[serde(default)]")
            .field_attribute(".flare.runtime.RebuildSpeculation.mtp_only", "#[serde(default)]")
            .field_attribute(".flare.runtime.RebuildManifest.online_mxfp8_scope", "#[serde(default)]")
            .field_attribute(".flare.runtime.RebuildManifest.context_parallel_size", "#[serde(default)]")
            .field_attribute(".flare.runtime.RebuildManifest.prompt_logprobs", "#[serde(default)]")
            .field_attribute(".flare.runtime.RebuildManifest.autotune_effort", "#[serde(default)]")
            .field_attribute(".flare.runtime.RebuildManifest.native_dense_activations", "#[serde(default)]")
            .field_attribute(".flare.runtime.RebuildManifest.lock_gpu_clocks", "#[serde(default)]")
            .field_attribute(".flare.runtime.RebuildManifest.reproduction_args", "#[serde(default)]")
            .field_attribute(".flare.runtime.RebuildManifest.row_shard_prefill", "#[serde(default)]")
            .field_attribute(
                ".flare.runtime.ExecutionGraph.packed_token_capacity",
                "#[serde(default)]",
            )
            .field_attribute(
                ".flare.runtime.Execution.persistent_workers",
                "#[serde(default)]",
            )
            .field_attribute(
                ".flare.runtime.Execution.async_transfers",
                "#[serde(default)]",
            )
            .field_attribute(
                ".flare.runtime.AsyncTransfer.device_completions",
                "#[serde(default)]",
            )
            .field_attribute(
                ".flare.runtime.AsyncTransfer.extents",
                "#[serde(default)]",
            )
            .field_attribute(
                ".flare.runtime.PersistentWorker.metrics",
                "#[serde(default)]",
            )
            .field_attribute(
                ".flare.runtime.PersistentWorker.metrics_count",
                "#[serde(default)]",
            )
            .field_attribute(".flare.runtime.Sizing.minimum", "#[serde(default)]")
            .field_attribute(".flare.runtime.Sizing.pin_in_device", "#[serde(default)]")
            .field_attribute(".flare.runtime.HistoryRegion.replicated", "#[serde(default)]")
            .field_attribute(".flare.runtime.ToolParser.open", "#[serde(default)]")
            .field_attribute(".flare.runtime.ToolParser.close", "#[serde(default)]")
            .field_attribute(".flare.runtime.ToolParser.args_marker", "#[serde(default)]")
            .field_attribute(".flare.runtime.ToolParser.call_id_marker", "#[serde(default)]")
            .field_attribute(".flare.runtime.ModelContract.iteration_bounds", "#[serde(default)]")
            .field_attribute(".flare.runtime.ModelContract.audio_input", "#[serde(default)]")
            .field_attribute(".flare.runtime.AudioInputCapacity.feature_slots", "#[serde(default)]")
            .field_attribute(".flare.runtime.AudioInputCapacity.sample_rate", "#[serde(default)]")
            .field_attribute(".flare.runtime.AudioInputCapacity.channels", "#[serde(default)]")
            .field_attribute(".flare.runtime.AudioInputCapacity.max_samples", "#[serde(default)]")
            .field_attribute(".flare.runtime.AudioInputCapacity.supports_ref_text", "#[serde(default)]")
            .field_attribute(".flare.runtime.FrontendContract.speech", "#[serde(default)]")
            .field_attribute(".flare.runtime.SpeechFrontend.languages", "#[serde(default)]")
            .field_attribute(".flare.runtime.SpeechFrontend.default_language", "#[serde(default)]")
            .field_attribute(".flare.runtime.SpeechFrontend.supports_instructions", "#[serde(default)]")
            .field_attribute(".flare.runtime.GraphContract.outputs", "#[serde(default)]")
            .field_attribute(".flare.runtime.OutputBinding.rate_hz", "#[serde(default)]")
            .field_attribute(".flare.runtime.OutputBinding.default_variant", "#[serde(default)]")
            .field_attribute(".flare.runtime.ExecutionGraph.output_bindings", "#[serde(default)]")
            .field_attribute(".flare.runtime.ExecutionGraph.grammar_delivery", "#[serde(default)]")
            .field_attribute(".flare.runtime.Execution.grammar_delivery", "#[serde(default)]")
            .field_attribute(".flare.runtime.OutputReadback.rank_zero_only", "#[serde(default)]")
            .field_attribute(
                ".flare.runtime.VisionCapacity.patch_features",
                "#[serde(default)]",
            )
            .compile_protos(&["proto/runtime_core.proto"], &["proto"])
            .expect("compile runtime core protobuf schema");
        // The payload schema imports the execution schema and refers to the generated types
        // instead of restating them.
        let mut core = prost_build::Config::new();
        core
            .protoc_arg("--experimental_allow_proto3_optional")
            .type_attribute(".", "#[derive(serde::Serialize, serde::Deserialize)]")
            .field_attribute(".flare.core.DeploymentBody.preparation", "#[serde(default)]")
            .field_attribute(".flare.core.RankBody.strided_initializers", "#[serde(default)]")
            .field_attribute(".flare.core.PayloadLocation.external_repository_id", "#[serde(default)]")
            .field_attribute(".flare.core.LocationSet.external_repositories", "#[serde(default)]")
            .field_attribute(".flare.core.StridedField.inner_count", "#[serde(default)]")
            .field_attribute(".flare.core.StridedField.inner_source_stride", "#[serde(default)]")
            .field_attribute(".flare.core.StridedField.inner_destination_stride", "#[serde(default)]")
            .extern_path(".flare.runtime", "crate::runtime_core::wire")
            .compile_protos(&["proto/core.proto"], &["proto"])
            .expect("compile payload core protobuf schema");
    }
}
