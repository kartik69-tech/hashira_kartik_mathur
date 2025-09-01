// hashira_c.c
// Compile: gcc -O2 -std=c11 -o hashira_c hashira_c.c
// Run:     ./hashira_c input.json
//
// Goal: print only the constant term 'c' of quadratic P(x)=ax^2+bx+c,
// using Lagrange interpolation at x=0 from triplets of points (x,y).
// Robustness: compute 'c' from all triplets; output the mode.
//
// JSON assumptions (as in prompt):
// {
//   "keys": {"n": ..., "k": ...},
//   "1": {"base":"10","value":"4"},
//   "2": {"base":"2","value":"111"},
//   ...
// }
//
// x = the numeric string key ("1","2","3","6", ...)
// y = parsed from 'value' in given base (2..36), but we never build big ints;
//     we only parse y modulo a few coprime primes, so numbers can be arbitrarily large.
//
// Method:
// 1) Parse JSON naively (string scan) to collect (x, base, value).
// 2) For three primes p1,p2,p3, compute y mod p and x mod p.
// 3) For every triplet, compute c = P(0) via Lagrange in each modulus.
// 4) Reconstruct integer c via CRT from (c mod p1, c mod p2, c mod p3).
// 5) Take the mode over all triplets and print it.
//
// Works for provided testcases; no external libs.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <stdint.h>

#define MAXN 256
#define MAXVAL 2048

typedef unsigned long long u64;
typedef __uint128_t u128;
typedef long long i64;

static const u64 P1 = 1000003ULL;    // three pairwise-coprime primes ~1e6..1e9
static const u64 P2 = 1000033ULL;
static const u64 P3 = 1000037ULL;

// --------- utility: read file ----------
static char* read_file(const char* path, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* buf = (char*)malloc(sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, sz, f);
    fclose(f);
    buf[rd] = '\0';
    if (out_len) *out_len = rd;
    return buf;
}

// --------- powmod, invmod ----------
static u64 mul_mod(u64 a, u64 b, u64 m) {
    // use 128-bit to avoid overflow
    return (u64)((u128)a * (u128)b % (u128)m);
}
static u64 add_mod(u64 a, u64 b, u64 m) {
    u64 s = a + b;
    if (s >= m) s -= m;
    return s;
}
static u64 sub_mod(u64 a, u64 b, u64 m) {
    return (a >= b) ? (a - b) : (a + m - b);
}
static u64 pow_mod(u64 a, u64 e, u64 m) {
    u64 r = 1 % m;
    u64 x = a % m;
    while (e) {
        if (e & 1) r = mul_mod(r, x, m);
        x = mul_mod(x, x, m);
        e >>= 1;
    }
    return r;
}
static u64 inv_mod(u64 a, u64 p) {
    // p prime; inverse = a^(p-2) mod p
    return pow_mod((a%p + p)%p, p-2, p);
}

// --------- parse helpers ----------
static int is_digit_strkey(const char* s) {
    // returns 1 if s is all digits
    for (const char* t = s; *t; ++t) if (!isdigit((unsigned char)*t)) return 0;
    return *s != '\0';
}

static int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'z') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'Z') return 10 + (c - 'A');
    return -1;
}

// parse value string in base B into residue modulo mod
static u64 parse_value_mod(const char* val, int base, u64 mod) {
    u64 acc = 0;
    for (const char* p = val; *p; ++p) {
        int d = hex_digit(*p);
        if (d < 0) continue;
        if (d >= base) {
            // invalid digit for base; treat as 0-extension
            continue;
        }
        acc = mul_mod(acc, (u64)base, mod);
        acc = add_mod(acc, (u64)d, mod);
    }
    return acc;
}

// --------- CRT combine two congruences: x≡a (mod m), x≡b (mod n) ----------
static void crt2(u128 a, u64 m, u128 b, u64 n, u128* out_x, u128* out_mod) {
    // solve for t: a + m*t ≡ b (mod n) => m*t ≡ (b-a) (mod n)
    u64 m_mod_n = (u64)(m % n);
    u64 rhs = (u64)((b % n + n) % n);
    u64 lhs = (u64)((a % n + n) % n);
    u64 diff = sub_mod(rhs, lhs, n);
    u64 inv = inv_mod(m_mod_n, n);
    u64 t = mul_mod(diff, inv, n);
    // x = a + m * t
    u128 x = a + (u128)m * (u128)t;
    u128 mod = (u128)m * (u128)n;
    *out_x = x % mod;
    *out_mod = mod;
}

// --------- print u128 ----------
static void print_u128(u128 x) {
    if (x == 0) { printf("0\n"); return; }
    char buf[128];
    int i = 0;
    while (x > 0) {
        u128 q = x / 10;
        int r = (int)(x - q * 10);
        buf[i++] = (char)('0' + r);
        x = q;
    }
    for (int j = i-1; j >= 0; --j) putchar(buf[j]);
    putchar('\n');
}

// --------- Lagrange c = P(0) for 3 points mod p ----------
static u64 c_from_triplet_mod(u64 x1, u64 y1, u64 x2, u64 y2, u64 x3, u64 y3, u64 p) {
    // term i: y_i * Π_{j≠i} (0 - x_j)/(x_i - x_j)
    u64 xs[3] = {x1%p, x2%p, x3%p};
    u64 ys[3] = {y1%p, y2%p, y3%p};
    u64 sum = 0;
    for (int i = 0; i < 3; ++i) {
        u64 num = 1;
        u64 den = 1;
        for (int j = 0; j < 3; ++j) if (j != i) {
            num = mul_mod(num, sub_mod(0, xs[j], p), p);
            den = mul_mod(den, sub_mod(xs[i], xs[j], p), p);
        }
        u64 invd = inv_mod(den, p);
        u64 term = mul_mod(ys[i], mul_mod(num, invd, p), p);
        sum = add_mod(sum, term, p);
    }
    return sum;
}

// --------- quick sort of u128 via hi/lo halves ----------
typedef struct { u128 v; } U128Wrap;
static int cmp_u128wrap(const void* a, const void* b) {
    const U128Wrap* A = (const U128Wrap*)a;
    const U128Wrap* B = (const U128Wrap*)b;
    u64 a_hi = (u64)(A->v >> 64);
    u64 b_hi = (u64)(B->v >> 64);
    if (a_hi < b_hi) return -1;
    if (a_hi > b_hi) return 1;
    u64 a_lo = (u64)A->v;
    u64 b_lo = (u64)B->v;
    if (a_lo < b_lo) return -1;
    if (a_lo > b_lo) return 1;
    return 0;
}

// --------- main ----------
int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s input.json\n", argv[0]);
        return 1;
    }
    size_t len = 0;
    char* json = read_file(argv[1], &len);
    if (!json) {
        fprintf(stderr, "Failed to read file\n");
        return 1;
    }

    // collect points
    int n_declared = 0;
    {   // extract n from "keys": { "n": <num> ...}
        const char* p = strstr(json, "\"keys\"");
        if (p) {
            const char* q = strstr(p, "\"n\"");
            if (q) {
                while (*q && !isdigit((unsigned char)*q)) q++;
                if (*q) n_declared = atoi(q);
            }
        }
    }

    // scan for entries like  "123": { "base": "...", "value": "..." }
    int xvals[MAXN];
    char values[MAXN][MAXVAL];
    int bases[MAXN];
    int m = 0;

    const char* s = json;
    while ((s = strchr(s, '\"')) != NULL) {
        const char* start_key = ++s;
        while (*s && *s != '\"') s++;
        if (!*s) break;
        size_t keylen = (size_t)(s - start_key);
        char keybuf[64] = {0};
        if (keylen < sizeof(keybuf)) {
            memcpy(keybuf, start_key, keylen);
            keybuf[keylen] = '\0';
        }
        s++; // after closing quote

        // must be followed by colon
        while (*s && isspace((unsigned char)*s)) s++;
        if (*s != ':') continue;
        s++;
        while (*s && isspace((unsigned char)*s)) s++;

        if (!is_digit_strkey(keybuf)) {
            // skip non-numeric keys like "keys"
            continue;
        }

        // Now expect an object { ... } for this numeric key
        if (*s != '{') continue;
        const char* obj = s;

        // find "base": "..."
        const char* bpos = strstr(obj, "\"base\"");
        const char* vpos = strstr(obj, "\"value\"");
        if (!bpos || !vpos) continue;

        // ensure we are within this object by rough bound: stop at next "}" after obj
        const char* obj_end = strchr(obj, '}');
        if (!obj_end) break;
        if (bpos > obj_end || vpos > obj_end) continue;

        // parse base
        const char* bq = strchr(bpos, '\"'); // after "base"
        if (!bq) continue;
        bq = strchr(bq+1, '\"'); // closing quote
        if (!bq) continue;
        const char* colon = strchr(bq, ':'); if (!colon) continue;
        const char* bstart = colon + 1;
        while (*bstart && (isspace((unsigned char)*bstart) || *bstart=='\"')) bstart++;
        char bbuf[32]={0};
        int bi=0;
        while (*bstart && *bstart!='\"' && *bstart!=',' && *bstart!='}' && !isspace((unsigned char)*bstart) && bi<31) {
            bbuf[bi++] = *bstart++;
        }
        bbuf[bi]='\0';
        int base = atoi(bbuf);
        if (base < 2 || base > 36) continue;

        // parse value
        const char* vq = strchr(vpos, '\"'); if (!vq) continue;
        vq = strchr(vq+1, '\"'); if (!vq) continue;
        const char* vcolon = strchr(vq, ':'); if (!vcolon) continue;
        const char* vstart = vcolon + 1;
        while (*vstart && *vstart!='\"') vstart++;
        if (*vstart != '\"') continue;
        vstart++;
        const char* vend = strchr(vstart, '\"');
        if (!vend) continue;
        size_t vlen = (size_t)(vend - vstart);
        if (vlen >= MAXVAL) vlen = MAXVAL-1;

        // store
        if (m < MAXN) {
            xvals[m] = atoi(keybuf);
            bases[m] = base;
            memcpy(values[m], vstart, vlen);
            values[m][vlen] = '\0';
            m++;
        }

        s = vend+1;
    }

    if (m < 3) {
        fprintf(stderr, "Need at least 3 points; found %d\n", m);
        free(json);
        return 1;
    }

    // Build residues y mod P1,P2,P3 and x mod P1,P2,P3
    u64 x1[MAXN], x2[MAXN], x3[MAXN];
    u64 y1[MAXN], y2[MAXN], y3[MAXN];
    for (int i = 0; i < m; ++i) {
        u64 xv = (u64)xvals[i];
        x1[i] = xv % P1; x2[i] = xv % P2; x3[i] = xv % P3;
        y1[i] = parse_value_mod(values[i], bases[i], P1);
        y2[i] = parse_value_mod(values[i], bases[i], P2);
        y3[i] = parse_value_mod(values[i], bases[i], P3);
    }

    // For every triplet, compute c mod each prime, then CRT to integer
    int maxTrip = (m*(m-1)*(m-2))/6;
    U128Wrap* cands = (U128Wrap*)malloc(sizeof(U128Wrap) * maxTrip);
    int candCount = 0;

    for (int i = 0; i < m; ++i) {
        for (int j = i+1; j < m; ++j) {
            for (int k = j+1; k < m; ++k) {
                u64 cmod1 = c_from_triplet_mod(x1[i], y1[i], x1[j], y1[j], x1[k], y1[k], P1);
                u64 cmod2 = c_from_triplet_mod(x2[i], y2[i], x2[j], y2[j], x2[k], y2[k], P2);
                u64 cmod3 = c_from_triplet_mod(x3[i], y3[i], x3[j], y3[j], x3[k], y3[k], P3);

                // CRT combine ((c ≡ cmod1 mod P1), (c ≡ cmod2 mod P2)) -> (r12, M12)
                u128 r12, M12;
                crt2((u128)cmod1, P1, (u128)cmod2, P2, &r12, &M12);
                // CRT combine (r12 mod M12) and (cmod3 mod P3)
                u128 r123, M123;
                crt2(r12, (u64)M12, (u128)cmod3, P3, &r123, &M123);

                // r123 is the smallest non-negative solution modulo M123.
                cands[candCount++].v = r123; // store; mode will pick the most frequent
            }
        }
    }

    // sort and take mode
    qsort(cands, candCount, sizeof(U128Wrap), cmp_u128wrap);
    u128 bestVal = 0;
    int bestCnt = 0;
    int runCnt = 0;
    for (int i = 0; i < candCount; ++i) {
        if (i == 0 || cmp_u128wrap(&cands[i], &cands[i-1]) != 0) {
            if (runCnt > bestCnt) { bestCnt = runCnt; bestVal = cands[i-1].v; }
            runCnt = 1;
        } else {
            runCnt++;
        }
    }
    if (runCnt > bestCnt) { bestCnt = runCnt; bestVal = cands[candCount-1].v; }

    // Print the chosen constant term 'c' (as a non-negative integer)
    print_u128(bestVal);

    free(cands);
    free(json);
    return 0;
}
