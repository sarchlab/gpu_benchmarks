#include "../../../common_hip/gfx942_scalar.inc"
service service_dec, dec, clean
service service_load, load, clean
service service_add, add, clean

.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - SERVICE_META(service_dec)
  - SERVICE_META(service_load)
  - SERVICE_META(service_add)
...
.end_amdgpu_metadata
.section ".note.GNU-stack","",@progbits
