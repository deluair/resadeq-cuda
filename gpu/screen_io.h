// Private stream format shared by the Metal runner and the C reference.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct { int days, hours, energy; } Annual;
static unsigned years, seed, workers, repeats;
static int block, power, residual[8760];

static int read_screen(void) {
    if (scanf("%u%u%d%d%u%u", &years, &seed, &block, &power, &workers, &repeats) != 6 ||
        !years || years > UINT32_MAX / 8760 || !workers || workers > 1024 ||
        !repeats || repeats > 100 || block < 0 || block > 1000000 ||
        power < 0 || power > 1000000)
        return 0;
    int64_t worst = 0;
    for (int i = 0; i < 8760; i++) {
        if (scanf("%d", &residual[i]) != 1 || residual[i] < -2000000 || residual[i] > 1000000)
            return 0;
        if (residual[i] > 0) worst += residual[i];
    }
    return worst <= INT32_MAX;
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec * 1e-6;
}

static void write_annual(const Annual *out) {
    for (unsigned y = 0; y < years; ++y)
        printf("%d %d %d\n", out[y].days, out[y].hours, out[y].energy);
}
