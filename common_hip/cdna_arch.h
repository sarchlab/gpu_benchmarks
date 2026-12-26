#pragma once
#include <string.h>

// HIP appends optional processor features such as :sramecc+:xnack-.
static inline bool bench_cdna_arch(const char *name) {
    return (!strncmp(name, "gfx942", 6) || !strncmp(name, "gfx950", 6)) &&
           (name[6] == '\0' || name[6] == ':');
}
