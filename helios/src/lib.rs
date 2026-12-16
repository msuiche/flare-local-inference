/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

pub mod async_transfer;
pub mod cache;
#[cfg(all(test, feature = "frontend"))]
#[path = "../tests/support/templates.rs"]
mod template_fixtures;
mod cuda;
mod queued_copy;
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub mod engram;
pub mod error;
pub mod execution;
#[cfg(feature = "grammar")]
pub mod grammar;
pub mod grammar_delivery;
pub mod model;
pub mod nvml;
pub mod offload;
mod os;
#[cfg(any(feature = "server", all(kani, feature = "runtime-core")))]
#[cfg_attr(all(kani, not(feature = "server")), allow(dead_code))]
pub mod output;
#[cfg(feature = "runtime-core")]
pub mod core;
mod replay;
#[cfg(feature = "runtime-core")]
pub mod runtime_core;
pub mod scheduler;
#[cfg(feature = "server")]
pub mod server;
pub mod startup;

#[cfg(feature = "frontend")]
pub mod frontend;

pub use cuda::current_context;
pub use flare_eos::{
    FileReadAt, allocate_aligned, direct_reopen, free_aligned, raise_open_file_limit,
    release_page_cache, release_page_cache_range, total_host_memory,
};
pub use replay::{BufferSpan, Completion, GraphBundle, ReplayWorker, Shutdown};

pub use error::{AdmissionError, CudaError, Error, ExecutionError, Failure, FrontendError};
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(any(feature = "frontend", feature = "server", all(kani, feature = "runtime-core")))]
pub(crate) fn floor_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}
