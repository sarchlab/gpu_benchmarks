#include "../../../common_hip/gfx942_scalar.inc"
service poll_clean, load, clean
service poll_store, load, store
service poll_dec, load, dec

.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - SERVICE_META(poll_clean)
  - SERVICE_META(poll_store)
  - SERVICE_META(poll_dec)
...
.end_amdgpu_metadata
.section ".note.GNU-stack","",@progbits
