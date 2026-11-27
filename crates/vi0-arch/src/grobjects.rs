//! The objects made on a channel bound to the graphics engine: the 3D object that
//! r535_gr_oneinit (`r535_gr.c`) allocates to make GSP-RM build its golden context,
//! and a compute object made the same way. Classes from `rm_ga1xx.c` (ga1xx_gpu.gr.class)
//! and `nvif/class.h`; nvkm_rm_gr_new (`rm_gr.c`) offers them as the engine's classes.

use alloc::vec::Vec;

/// AMPERE_B (class.h), the 3D class ga1xx_gpu selects.
pub const AMPERE_B: u32 = 0x0000_C797;
/// AMPERE_COMPUTE_B (class.h), the compute class ga1xx_gpu selects.
pub const AMPERE_COMPUTE_B: u32 = 0x0000_C7C0;
/// NV2080_ENGINE_TYPE_GR0: the engineType r535_gr_promote_ctx sets.
pub const GR_ENGINE_TYPE: u32 = 1;

/// NVKM_RM_THREED, the handle r535_gr_oneinit gives the 3D object.
pub fn threed_handle() -> u32 {
    0x9700_0000
}

/// Our own handle for the compute object: 0xC0DE_0000 | the class's low 16 bits.
pub fn compute_handle() -> u32 {
    0xC0DE_0000 | (AMPERE_COMPUTE_B & 0xFFFF)
}

/// The GSP_RM_ALLOC parameters for the 3D object under `channel`; nvkm_gsp_rm_alloc
/// is called with size 0, so there are no parameter bytes (32 bytes in all).
pub fn threed_request(client: u32, channel: u32) -> Vec<u8> {
    crate::rmalloc::alloc(client, channel, threed_handle(), AMPERE_B, &[])
}

/// The GSP_RM_ALLOC parameters for the compute object under `channel`, made the same way.
pub fn compute_request(client: u32, channel: u32) -> Vec<u8> {
    crate::rmalloc::alloc(client, channel, compute_handle(), AMPERE_COMPUTE_B, &[])
}
