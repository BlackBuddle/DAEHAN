#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Library surface for `daehanctl` (L4 control plane, OOBE initializer, model registry,
//! air-gapped cascade router, hardened `curl` HTTPS transport, confined `@cli` bridge,
//! and loopback OpenAI/Anthropic/Solace HTTP bridge).

pub mod agent_compat;
pub mod agent_compat_responses;
pub mod agent_connect;
pub mod apps;
pub mod connect_targets;
pub mod self_verify;
pub mod eval;
pub mod http_gateway_util;
pub mod init_oobe;
pub mod mcp_server;
pub mod mcp_solace_tools;
pub mod model_check_header;
pub mod model_registry;
pub mod openai_server;
pub mod openai_wire;
pub mod openai_wire_tools;
pub mod os_bus_http;
pub mod os_bus_http_v42;
pub mod os_comp_http;
pub mod os_events_http;
pub mod os_fs_browse_http;
pub mod os_model_delete;
pub mod os_models_http;
pub mod os_settings_http;
pub mod providers;
pub mod systemone_http;

pub use apps::solace as solace_bridge;
