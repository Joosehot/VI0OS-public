//! The objects made on a channel bound to the graphics engine: the 3D object that
//! r535_gr_oneinit (`r535_gr.c`) allocates to make GSP-RM build its golden context,
//! and a compute object made the same way. The card is an AD104 (Ada), so the classes
//! are the Ada ones from `nvif/class.h` (ADA_A, ADA_COMPUTE_A), as nouveau's ad10x gpu
//! table selects them, not ga1xx_gpu's Ampere classes; nvkm_rm_gr_new (`rm_gr.c`)
//! offers them as the engine's classes.

use alloc::vec::Vec;

/// ADA_A (class.h), the 3D class of AD10x.
pub const ADA_A: u32 = 0x0000_C997;
/// ADA_COMPUTE_A (class.h), the compute class of AD10x.
pub const ADA_COMPUTE_A: u32 = 0x0000_C9C0;
/// NV2080_ENGINE_TYPE_GR0: the engineType r535_gr_promote_ctx sets.
pub const GR_ENGINE_TYPE: u32 = 1;

/// NVKM_RM_THREED, the handle r535_gr_oneinit gives the 3D object.
pub fn threed_handle() -> u32 {
    0x9700_0000
}

/// Our own handle for the compute object: 0xC0DE_0000 | the class's low 16 bits
/// (0xC0DE_C9C0 for ADA_COMPUTE_A).
pub fn compute_handle() -> u32 {
    0xC0DE_0000 | (ADA_COMPUTE_A & 0xFFFF)
}

/// The GSP_RM_ALLOC parameters for the 3D object (ADA_A) under `channel`;
/// nvkm_gsp_rm_alloc is called with size 0, so there are no parameter bytes
/// (32 bytes in all).
pub fn threed_request(client: u32, channel: u32) -> Vec<u8> {
    crate::rmalloc::alloc(client, channel, threed_handle(), ADA_A, &[])
}

/// The GSP_RM_ALLOC parameters for the compute object (ADA_COMPUTE_A) under
/// `channel`, made the same way.
pub fn compute_request(client: u32, channel: u32) -> Vec<u8> {
    crate::rmalloc::alloc(client, channel, compute_handle(), ADA_COMPUTE_A, &[])
}
