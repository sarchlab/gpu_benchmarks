// Counts include the seven register initializers and s_endpgm. Use the same
// list for the assembly bodies, their code-object metadata, and host lookup.
#define IFETCH_COUNTS(X) \
    X(50) X(100) X(127) X(128) X(129) X(130) X(150) X(200) \
    X(250) X(255) X(256) X(257) X(258) X(300) X(350) X(383) \
    X(384) X(385) X(386) X(400) X(450) X(500)
