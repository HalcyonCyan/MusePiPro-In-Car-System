/* Minimal standalone SHA-1 test — compile & run on board with: g++ -o sha1_test sha1_test.cpp && ./sha1_test */
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>

#define SHA1_BLOCK_SIZE 64

typedef struct {
    uint32_t state[5];
    uint64_t count;
    uint8_t buffer[SHA1_BLOCK_SIZE];
} SHA1_CTX;

#define ROTL32(x, n) (((x) << (n)) | ((x) >> (32 - (n))))

static void sha1_transform(uint32_t state[5], const uint8_t block[64]) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)block[i*4] << 24) | ((uint32_t)block[i*4+1] << 16) |
               ((uint32_t)block[i*4+2] << 8) | block[i*4+3];
    for (int i = 16; i < 80; i++)
        w[i] = ROTL32(w[i-3] ^ w[i-8] ^ w[i-14] ^ w[i-16], 1);

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3], e = state[4];
    uint32_t f, k, temp;
    for (int i = 0; i < 80; i++) {
        if (i < 20)      { f = (b & c) | (~b & d);     k = 0x5A827999; }
        else if (i < 40) { f = b ^ c ^ d;              k = 0x6ED9EBA1; }
        else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDC; }
        else             { f = b ^ c ^ d;              k = 0xCA62C1D6; }
        temp = ROTL32(a, 5) + f + e + k + w[i];
        e = d; d = c; c = ROTL32(b, 30); b = a; a = temp;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d; state[4] += e;
}

static void sha1_init(SHA1_CTX *ctx) {
    ctx->state[0] = 0x67452301;
    ctx->state[1] = 0xEFCDAB89;
    ctx->state[2] = 0x98BADCFE;
    ctx->state[3] = 0x10325476;
    ctx->state[4] = 0xC3D2E1F0;
    ctx->count = 0;
}

static void sha1_update(SHA1_CTX *ctx, const uint8_t *data, size_t len) {
    size_t idx = (size_t)((ctx->count >> 3) & 0x3F);
    ctx->count += (uint64_t)len << 3;
    for (size_t i = 0; i < len; i++) {
        ctx->buffer[idx++] = data[i];
        if (idx >= 64) {
            sha1_transform(ctx->state, ctx->buffer);
            idx = 0;
        }
    }
}

static void sha1_final(SHA1_CTX *ctx, uint8_t digest[20]) {
    size_t idx = (size_t)((ctx->count >> 3) & 0x3F);
    ctx->buffer[idx++] = 0x80;
    if (idx > 56) {
        memset(ctx->buffer + idx, 0, 64 - idx);
        sha1_transform(ctx->state, ctx->buffer);
        idx = 0;
    }
    memset(ctx->buffer + idx, 0, 56 - idx);
    uint64_t bits = ctx->count;
    for (int i = 0; i < 8; i++)
        ctx->buffer[56 + i] = (uint8_t)(bits >> (56 - i * 8));
    sha1_transform(ctx->state, ctx->buffer);
    for (int i = 0; i < 20; i++)
        digest[i] = (uint8_t)(ctx->state[i >> 2] >> (24 - (i & 3) * 8));
}

/* Print digest as hex */
static void print_digest(const uint8_t d[20], const char *label) {
    printf("%s: ", label);
    for (int i = 0; i < 20; i++) printf("%02x", d[i]);
    printf("\n");
}

/* Check against expected */
static int check(const uint8_t d[20], const char *expected, const char *name) {
    char hex[48];
    for (int i = 0; i < 20; i++) sprintf(hex + i*2, "%02x", d[i]);
    hex[40] = 0;
    int pass = (strcmp(hex, expected) == 0);
    printf("  [%s] %s\n", pass ? "PASS" : "FAIL", name);
    printf("    got:      %s\n", hex);
    printf("    expected: %s\n", expected);
    return pass;
}

int main() {
    int all_pass = 1;
    uint8_t d[20];
    SHA1_CTX ctx;

    /* Test 1: SHA-1("abc") */
    sha1_init(&ctx);
    sha1_update(&ctx, (const uint8_t*)"abc", 3);
    sha1_final(&ctx, d);
    print_digest(d, "SHA1(\"abc\")");
    all_pass &= check(d, "a9993e364706816aba3e25717850c26c9cd0d89d", "abc");

    /* Test 2: 56 bytes (padding crosses block boundary) */
    {
        const char *msg = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        sha1_init(&ctx);
        sha1_update(&ctx, (const uint8_t*)msg, strlen(msg));
        sha1_final(&ctx, d);
        print_digest(d, "SHA1(56B)");
        all_pass &= check(d, "84983e441c3bd26ebaae4aa1f95129e5e54670f1", "56 bytes");
    }

    /* Test 3: 1000 'a' (many blocks in update) */
    {
        char msg[1000];
        memset(msg, 'a', 1000);
        sha1_init(&ctx);
        sha1_update(&ctx, (const uint8_t*)msg, 1000);
        sha1_final(&ctx, d);
        print_digest(d, "SHA1(1000 'a')");
        all_pass &= check(d, "b858f294931228bd89f2f1a85e6c91ff52a0d5a2", "1000 a's");
    }

    /* Test 4: 60 bytes (WS accept — data + magic GUID, multi-block in final) */
    {
        const char *key = "dGhlIHNhbXBsZSBub25jZQ==";
        const char *magic = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
        char combined[256];
        int kl = strlen(key);
        int ml = strlen(magic);
        memcpy(combined, key, kl);
        memcpy(combined + kl, magic, ml);
        sha1_init(&ctx);
        sha1_update(&ctx, (const uint8_t*)combined, kl + ml);
        sha1_final(&ctx, d);
        print_digest(d, "SHA1(WS accept)");
        all_pass &= check(d, "b37a4f2cc0624f1690f64606cf385945b2bec4ea", "WS accept");
    }

    /* Test 5: incremental update (call update multiple times) */
    {
        sha1_init(&ctx);
        sha1_update(&ctx, (const uint8_t*)"abc", 3);
        sha1_final(&ctx, d);
        uint8_t d_inc[20];
        sha1_init(&ctx);
        sha1_update(&ctx, (const uint8_t*)"a", 1);
        sha1_update(&ctx, (const uint8_t*)"b", 1);
        sha1_update(&ctx, (const uint8_t*)"c", 1);
        sha1_final(&ctx, d_inc);
        int match = (memcmp(d, d_inc, 20) == 0);
        printf("  [%s] incremental update\n", match ? "PASS" : "FAIL");
        all_pass &= match;
    }

    /* Test 6: 64 bytes exactly (boundary case: data fills block exactly) */
    {
        char msg[64];
        memset(msg, 'a', 64);
        sha1_init(&ctx);
        sha1_update(&ctx, (const uint8_t*)msg, 64);
        sha1_final(&ctx, d);
        print_digest(d, "SHA1(64 'a')");
        all_pass &= check(d, "e0b8cc882bba4c301642dfd8e93a3dca2b3f09de", "64 a's");
    }

    /* Test 7: 128 bytes (exactly 2 blocks in update) */
    {
        char msg[128];
        memset(msg, 'b', 128);
        sha1_init(&ctx);
        sha1_update(&ctx, (const uint8_t*)msg, 128);
        sha1_final(&ctx, d);
        print_digest(d, "SHA1(128 'b')");
        all_pass &= check(d, "81d7a0dcaead79eefe5f94e2e23a6ec730f7be06", "128 b's");
    }

    printf("\n==== %s ====\n", all_pass ? "ALL PASSED" : "SOME FAILED");

    if (!all_pass) {
        printf("\nIf tests with multi-block updates fail, try:\n");
        printf("  g++ -O0 -o sha1_test sha1_test.cpp && ./sha1_test\n");
        printf("  (to rule out compiler optimization bugs)\n");
    }
    return all_pass ? 0 : 1;
}
