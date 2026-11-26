//! The first three GSP-RM objects (client, device, subdevice): class numbers, handles
//! and allocation parameters, as nouveau's r535_gsp_client_ctor, r535_gsp_device_ctor
//! and r535_gsp_subdevice_ctor (`r535/client.c`, `r535/device.c`) make them.

use alloc::{vec, vec::Vec};

/// NV01_ROOT: the client class (nvrm/client.h).
pub const NV01_ROOT: u32 = 0x0000;
/// NV01_DEVICE_0 (nvrm/device.h).
pub const NV01_DEVICE_0: u32 = 0x0080;
/// NV20_SUBDEVICE_0 (nvrm/device.h).
pub const NV20_SUBDEVICE_0: u32 = 0x2080;

/// NV0000_ALLOC_PARAMETERS, 108 bytes: hClient@0 (4), processID@4 (4),
/// processName@8 (100).
pub const CLIENT_PARAMS_LEN: usize = 108;
/// NV0080_ALLOC_PARAMETERS, 56 bytes: deviceId@0, hClientShare@4, hTargetClient@8,
/// hTargetDevice@12, flags@16 (4 each), padding@20 (4), vaSpaceSize@24,
/// vaStartInternal@32, vaLimitInternal@40 (8 each), vaMode@48 (4), tail padding@52 (4).
pub const DEVICE_PARAMS_LEN: usize = 56;
/// NV2080_ALLOC_PARAMETERS, 4 bytes: subDeviceId@0 (4).
pub const SUBDEVICE_PARAMS_LEN: usize = 4;

/// NVKM_RM_CLIENT(id): 0xC1D00000 | id.
pub fn client_handle(id: u32) -> u32 {
    0xC1D0_0000 | id
}

/// NVKM_RM_DEVICE: a fixed handle inside each client.
pub fn device_handle(_client: u32) -> u32 {
    0xDE1D_0000
}

/// NVKM_RM_SUBDEVICE: a fixed handle inside each client.
pub fn subdevice_handle(_client: u32) -> u32 {
    0x5D1D_0000
}

fn put(buf: &mut [u8], off: usize, v: u32) {
    if let Some(s) = buf.get_mut(off..off + 4) {
        s.copy_from_slice(&v.to_le_bytes());
    }
}

/// The client's parameters: hClient, processID = ~0, no process name (as nouveau).
pub fn client_params(client: u32) -> Vec<u8> {
    let mut b = vec![0u8; CLIENT_PARAMS_LEN];
    put(&mut b, 0, client);
    put(&mut b, 4, 0xFFFF_FFFF);
    b
}

/// The device's parameters: only hClientShare = the client, the rest zero.
pub fn device_params(client: u32) -> Vec<u8> {
    let mut b = vec![0u8; DEVICE_PARAMS_LEN];
    put(&mut b, 4, client);
    b
}

/// The subdevice's parameters: nouveau leaves them zero (subDeviceId 0).
pub fn subdevice_params() -> Vec<u8> {
    vec![0u8; SUBDEVICE_PARAMS_LEN]
}
