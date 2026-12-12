//! Live audio runtime (stub - being implemented).
use std::sync::Arc;
use crate::engine::Shared;

#[derive(Clone, Debug, PartialEq)]
pub struct DeviceInfo {
    pub id: String,
    pub name: String,
    /// Looks like a virtual cable (VB-CABLE, VoiceMeeter, BlackHole, null sink...).
    pub virtual_cable: bool,
    pub is_default: bool,
}

pub fn list_inputs() -> Vec<DeviceInfo> { Vec::new() }
pub fn list_outputs() -> Vec<DeviceInfo> { Vec::new() }

#[derive(Clone, Debug, Default)]
pub struct IoConfig {
    pub input_id: Option<String>,
    pub output_id: Option<String>,
    pub monitor_id: Option<String>,
    /// 0-based mic channel, u16::MAX = mix all channels.
    pub input_channel: u16,
}

pub struct Running {
    /// Human readable one-liner, e.g. "Mic 48000 Hz -> CABLE Input 48000 Hz".
    pub summary: String,
}

impl Running {
    /// True once any stream reported a fatal error (device unplugged ...).
    pub fn has_failed(&self) -> bool { false }
}

pub fn start(_cfg: &IoConfig, _shared: Arc<Shared>) -> Result<Running, String> { Err("todo".into()) }
