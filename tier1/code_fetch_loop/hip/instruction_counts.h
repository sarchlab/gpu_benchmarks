// Number of vector adds per iteration, shared by the assembler and launcher.
#define LOOP_COUNTS(X) X(1) X(2) X(3) X(4) X(5) X(8) X(9) \
    X(16) X(17) X(32) X(33) X(64) X(65) X(128) \
    X(129) X(256) X(257) X(384) X(385) X(512) X(513) \
    X(1024) X(1025) X(2048) X(2049) X(4096) X(4097) X(8192) \
    X(8193) X(16384) X(16385) X(32768) X(32769)
