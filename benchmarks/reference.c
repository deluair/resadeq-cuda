// Same 32-year tiles and scoped worker lifetime as the Rust CPU implementation.
#include "../gpu/screen_io.h"
#include <pthread.h>

static Annual *out;
enum { N = 32 };

static inline unsigned draw(unsigned x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

static void *simulate(void *opaque) {
    unsigned chunk = ((years + workers - 1) / workers + N - 1) / N * N;
    unsigned start = (uintptr_t)opaque * chunk;
    unsigned end = start + chunk < years ? start + chunk : years;
    for (unsigned base = start; base < end; base += N) {
        int soc[N], days[N] = {0}, hours[N] = {0}, energy[N] = {0};
        unsigned cutoff[N];
        int recharge = 4;
        for (int j = 0; j < N; j++) cutoff[j] = UINT32_MAX / 17;
        for (int j = 0; j < N; j++) soc[j] = 4 * power;
        for (unsigned day = 0; day < 365; day++) {
            int before[N];
            for (int j = 0; j < N; j++) before[j] = hours[j];
            for (unsigned t = day * 24; t < day * 24 + 24; ++t) {
                if (recharge >= 4 && residual[t] <= 0) {
                    for (int j = 0; j < N; j++) {
                        unsigned x = draw(((base + j) * 8760u + t) ^ seed);
                        cutoff[j] = x < cutoff[j] ? 0xf8000000u : 0x00800000u;
                    }
                    continue;
                }
                recharge = residual[t] <= -power ? recharge + 1 : 0;
                for (int j = 0; j < N; j++) {
                    unsigned x = draw(((base + j) * 8760u + t) ^ seed);
                    int down = x < cutoff[j];
                    cutoff[j] = down ? 0xf8000000u : 0x00800000u;
                    int gap = residual[t] - (down ? 0 : block);
                    int used = gap > power ? power : gap < -power ? -power : gap;
                    used = used < soc[j] ? used : soc[j];
                    soc[j] -= used;
                    if (soc[j] > 4 * power) soc[j] = 4 * power;
                    hours[j] += gap > used;
                    energy[j] += gap > used ? gap - used : 0;
                }
            }
            for (int j = 0; j < N; j++) days[j] += hours[j] != before[j];
        }
        for (unsigned j = 0; j < N && base + j < end; j++)
            out[base + j] = (Annual){days[j], hours[j], energy[j]};
    }
    return NULL;
}

int main(void) {
    if (!read_screen()) return 2;
    out = calloc(years, sizeof *out);
    pthread_t threads[1024];
    if (!out) return 3;
    for (unsigned r = 0; r <= repeats; r++) {
        double start = now_ms();
        for (uintptr_t i = 0; i < workers; i++)
            if (pthread_create(&threads[i], NULL, simulate, (void *)i)) return 4;
        for (unsigned i = 0; i < workers; i++)
            if (pthread_join(threads[i], NULL)) return 5;
        double elapsed = now_ms() - start;
        if (r) printf("%.9f\n", elapsed);
    }
    write_annual(out);
    free(out);
    return 0;
}
