// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! L4 application-domain layers isolated strictly inside `daehanctl` (`0` unsafe, `0` external crates):
//! - [`saebyeok`]: Dual security profiles (`desktop` | `saebyeok`), Pre-Body HTTP shield, `dht_`/`sbt_` RBAC token store,
//!   `models.toml` SHA-256 pin verifier, read-only ROS 2 state reader, and `daehanctl acp` JSON-RPC 2.0 stdio bridge.
//! - [`solace`]: `DAEHAN Solace` desktop companion contracts, pointer motion, grounding, FSM, and `/v1/solace/*` bridge.
//! - [`vlm`]: Multimodal vision preprocessing (`smart_resize_grid`), wire image parser (`data:image/*` + `sensory://`),
//!   and Qwen-VL `[0..1000]` grounding unprojection.

pub mod saebyeok;
pub mod solace;
pub mod vlm;
