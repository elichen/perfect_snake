#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define MAX_N 32
#define MAX_CELLS (MAX_N * MAX_N)
#define MAX_CYCLES 16
#define REPAIR_FILL_BANDS 10
#define REPAIR_BAND_CAP 256
#define REPAIR_HIST_LEN 128

/* Directions matching snake_env.py:
 * 0 = up (-1, 0), 1 = right (0, 1), 2 = down (1, 0), 3 = left (0, -1)
 */
static const int DR[4] = {-1, 0, 1, 0};
static const int DC[4] = {0, 1, 0, -1};

/* Termination reasons */
#define REASON_NONE  0
#define REASON_WALL  1
#define REASON_SELF  2
#define REASON_STALL 3
#define REASON_WIN   4

/* xoshiro256** PRNG */
static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

typedef struct {
    uint64_t s[4];
} Rng;

static void rng_seed(Rng *rng, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++) {
        rng->s[i] = splitmix64(&x);
    }
}

static inline uint64_t rng_next(Rng *rng) {
    const uint64_t result = rotl64(rng->s[1] * 5, 7) * 9;
    const uint64_t t = rng->s[1] << 17;
    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];
    rng->s[2] ^= t;
    rng->s[3] = rotl64(rng->s[3], 45);
    return result;
}

static inline uint32_t rng_randint(Rng *rng, uint32_t bound) {
    if (bound <= 1) return 0;
    /* Lemire unbiased bounded random */
    uint64_t x = (uint32_t)rng_next(rng);
    uint64_t m = x * (uint64_t)bound;
    uint32_t l = (uint32_t)m;
    if (l < bound) {
        uint32_t t = (-bound) % bound;
        while (l < t) {
            x = (uint32_t)rng_next(rng);
            m = x * (uint64_t)bound;
            l = (uint32_t)m;
        }
    }
    return (uint32_t)(m >> 32);
}

static inline double rng_uniform(Rng *rng) {
    return (double)(rng_next(rng) >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct {
    /* Ring buffer for snake body:
     * snake_r[head_ptr] is head.
     * Index i from head (0 <= i < length) is at (head_ptr + i) % area.
     * Tail is at (head_ptr + length - 1) % area.
     * Pushing new head: head_ptr = (head_ptr - 1 + area) % area.
     */
    int16_t snake_r[MAX_CELLS];
    int16_t snake_c[MAX_CELLS];
    uint8_t occ[MAX_CELLS];
    int head_ptr;
    int length;
    int direction;
    int food_r;
    int food_c;
    int steps_since_food;
    int score;
    int total_steps;
    int flipped;
    int is_curriculum;
    float prev_phi;
    float prev_tail_phi;
    Rng rng;
} SnakeState;

typedef struct {
    SnakeState slots[REPAIR_FILL_BANDS][REPAIR_BAND_CAP];
    int count[REPAIR_FILL_BANDS];
    int head[REPAIR_FILL_BANDS];
    uint64_t total_pushed;
} StatePool;

typedef struct {
    int num_envs;
    int n;
    int area;
    float gamma;
    float alpha;
    float collision_penalty;
    float stall_penalty;
    float tail_safety_pbrs;
    float tail_safety_pbrs_min_fill;
    float curriculum_prob;
    float curriculum_min_fill;
    float curriculum_max_fill;
    float flip_prob;
    int auto_reset;
    int compute_flood;
    int max_no_food_override; /* <= 0 means dynamic max(80 + 4*len, 2*n*n) */

    int num_cycles;
    int16_t cycles_r[MAX_CYCLES][MAX_CELLS];
    int16_t cycles_c[MAX_CYCLES][MAX_CELLS];

    SnakeState *envs;

    /* Optional training-only dedicated natural opening lanes (NULL/0 when disabled) */
    int num_opening_lanes;
    int opening_target_score;
    int opening_max_steps;
    int *opening_steps_left;
    uint64_t opening_segs_done;
    uint64_t opening_segs_reached;
    uint64_t opening_segs_collided;
    uint64_t opening_segs_stalled;

    /* Optional training-only pre-failure state reset buffer (NULL/0 when disabled) */
    int num_repair_lanes;
    int num_repair_free;
    int num_repair_nearmiss;
    int num_repair_trap;
    int num_repair_stall;
    int repair_max_steps;
    int repair_choice_mode; /* 0=legacy fixed trap offsets + fatal-only free; 1=last-K branching decisions */
    int repair_min_pool_size; /* minimum distinct states required before sampling a pool (prevents 1-state starvation) */
    float repair_late_weight; /* 0.0=uniform bands; e.g. 0.5=50% uniform + 50% (30% Band 8 / 70% Band 9) for trap_pool */
    uint64_t trap_band_draws[REPAIR_FILL_BANDS];
    int hist_len; /* 128 default; 512 when CFPI capture enabled */
    float nearmiss_margin;
    /* Optional training-only CFPI capture queue (allocated by vec_enable_cfpi_capture) */
    int cfpi_enabled;
    int cfpi_cap;
    int cfpi_count;
    uint64_t cfpi_next_incident;
    SnakeState *cfpi_states;
    uint8_t *cfpi_kinds;       /* 0=blunder/nearmiss, 1=trap_pred, 2=progress/stall_pred */
    uint8_t *cfpi_safe_masks;
    uint64_t *cfpi_incidents;
    int *ep_cfpi_blunder_pushes;
    SnakeState *hist_buf;
    int *hist_pos;
    int *hist_count;
    int *ep_free_pushes;
    int *ep_nearmiss_pushes;
    int *repair_steps_left;
    uint8_t *repair_active;
    uint8_t *repair_origin; /* 0=none, 1=free, 2=trap, 3=stall, 4=nearmiss */
    uint8_t *repair_ate;
    int *repair_start_score;
    StatePool *free_pool;
    StatePool *trap_pool;
    StatePool *stall_pool;
    StatePool *nearmiss_pool;
    uint64_t greedy_fatal_free_count;
    uint64_t greedy_checked_count;
    uint64_t repair_segs_done;
    uint64_t repair_segs_survived;
    uint64_t stall_events;
    uint64_t stall_segs_ate;
    uint64_t stall_segs_stalled;
    uint64_t stall_segs_collided;
    uint64_t stall_segs_cutoff_nofood;
    uint64_t draws_free;
    uint64_t draws_trap;
    uint64_t draws_stall;
} VecSnake;

static void build_cycles(VecSnake *v) {
    int n = v->n;
    int area = v->area;
    v->num_cycles = 0;
    if (n % 2 != 0) return;

    int16_t base_r[MAX_CELLS];
    int16_t base_c[MAX_CELLS];
    int idx = 0;
    for (int c = 0; c < n; c++) {
        base_r[idx] = 0;
        base_c[idx] = (int16_t)c;
        idx++;
    }
    for (int r = 1; r < n; r++) {
        if (r % 2 == 1) {
            for (int c = n - 1; c >= 1; c--) {
                base_r[idx] = (int16_t)r;
                base_c[idx] = (int16_t)c;
                idx++;
            }
        } else {
            for (int c = 1; c < n; c++) {
                base_r[idx] = (int16_t)r;
                base_c[idx] = (int16_t)c;
                idx++;
            }
        }
    }
    for (int r = n - 1; r >= 1; r--) {
        base_r[idx] = (int16_t)r;
        base_c[idx] = 0;
        idx++;
    }

    /* 8 dihedral transforms x 2 reversals = 16 cycles */
    for (int t = 0; t < 8; t++) {
        int transpose = (t >> 2) & 1;
        int flip_r = (t >> 1) & 1;
        int flip_c = t & 1;

        int16_t tr[MAX_CELLS], tc[MAX_CELLS];
        for (int i = 0; i < area; i++) {
            int r = base_r[i];
            int c = base_c[i];
            if (transpose) { int tmp = r; r = c; c = tmp; }
            if (flip_r) r = n - 1 - r;
            if (flip_c) c = n - 1 - c;
            tr[i] = (int16_t)r;
            tc[i] = (int16_t)c;
        }
        for (int rev = 0; rev < 2; rev++) {
            int16_t cand_r[MAX_CELLS], cand_c[MAX_CELLS];
            for (int i = 0; i < area; i++) {
                int src = rev ? (area - 1 - i) : i;
                cand_r[i] = tr[src];
                cand_c[i] = tc[src];
            }
            /* Deduplicate */
            int dup = 0;
            for (int k = 0; k < v->num_cycles; k++) {
                if (memcmp(v->cycles_r[k], cand_r, (size_t)area * sizeof(int16_t)) == 0 &&
                    memcmp(v->cycles_c[k], cand_c, (size_t)area * sizeof(int16_t)) == 0) {
                    dup = 1;
                    break;
                }
            }
            if (!dup && v->num_cycles < MAX_CYCLES) {
                memcpy(v->cycles_r[v->num_cycles], cand_r, (size_t)area * sizeof(int16_t));
                memcpy(v->cycles_c[v->num_cycles], cand_c, (size_t)area * sizeof(int16_t));
                v->num_cycles++;
            }
        }
    }
}

static inline float compute_phi(const VecSnake *v, const SnakeState *s) {
    if (s->food_r < 0) return 0.0f;
    int hr = s->snake_r[s->head_ptr];
    int hc = s->snake_c[s->head_ptr];
    int d = abs(hr - s->food_r) + abs(hc - s->food_c);
    int max_d = 2 * (v->n - 1);
    float d_norm = (max_d > 0) ? ((float)d / (float)max_d) : 0.0f;
    return -v->alpha * d_norm;
}

static int is_tail_reachable(const VecSnake *v, const SnakeState *s) {
    if (s->length < 2) return 1;
    int n = v->n;
    int area = v->area;
    int hr = s->snake_r[s->head_ptr];
    int hc = s->snake_c[s->head_ptr];
    int tail_pos = s->head_ptr + s->length - 1;
    if (tail_pos >= area) tail_pos -= area;
    int tr = s->snake_r[tail_pos];
    int tc = s->snake_c[tail_pos];
    if (abs(tr - hr) + abs(tc - hc) == 1) return 1;

    uint8_t vis[MAX_CELLS];
    memset(vis, 0, (size_t)area);
    int16_t qr[MAX_CELLS], qc[MAX_CELLS];
    int qh = 0, qt = 0;
    vis[hr * n + hc] = 1;
    qr[qt] = (int16_t)hr;
    qc[qt] = (int16_t)hc;
    qt++;
    while (qh < qt) {
        int r = qr[qh], c = qc[qh];
        qh++;
        for (int d = 0; d < 4; d++) {
            int nr = r + DR[d];
            int nc = c + DC[d];
            if (nr < 0 || nr >= n || nc < 0 || nc >= n) continue;
            if (nr == tr && nc == tc) return 1;
            int idx = nr * n + nc;
            if (vis[idx] || s->occ[idx]) continue;
            vis[idx] = 1;
            qr[qt] = (int16_t)nr;
            qc[qt] = (int16_t)nc;
            qt++;
        }
    }
    return 0;
}

static inline float compute_tail_phi(const VecSnake *v, const SnakeState *s) {
    if (v->tail_safety_pbrs == 0.0f) return 0.0f;
    if ((float)s->length / (float)v->area < v->tail_safety_pbrs_min_fill) return 0.0f;
    return is_tail_reachable(v, s) ? 0.0f : v->tail_safety_pbrs;
}

static inline int max_no_food(const VecSnake *v, const SnakeState *s) {
    if (v->max_no_food_override > 0) return v->max_no_food_override;
    int a = 80 + 4 * s->length;
    int b = 2 * v->area;
    return (a > b) ? a : b;
}

static void place_food(const VecSnake *v, SnakeState *s) {
    int empty_cells[MAX_CELLS];
    int count = 0;
    int area = v->area;
    for (int i = 0; i < area; i++) {
        if (!s->occ[i]) {
            empty_cells[count++] = i;
        }
    }
    if (count > 0) {
        int pick = empty_cells[rng_randint(&s->rng, (uint32_t)count)];
        s->food_r = pick / v->n;
        s->food_c = pick % v->n;
    } else {
        s->food_r = -1;
        s->food_c = -1;
    }
}

static inline void rot_and_flip(int n, int dir, int flipped, int r, int c, int *out_r, int *out_c) {
    int rr, cc;
    if (dir == 0) {
        rr = r; cc = c;
    } else if (dir == 1) {
        rr = n - 1 - c; cc = r;
    } else if (dir == 2) {
        rr = n - 1 - r; cc = n - 1 - c;
    } else {
        rr = c; cc = n - 1 - r;
    }
    if (flipped) {
        cc = n - 1 - cc;
    }
    *out_r = rr;
    *out_c = cc;
}

    /* Optional v2 full-observability board: int16 (-1=food, 0=empty, 1..L=tail..head) + stall_frac */
static void write_obs_v2_one(
    const VecSnake *v,
    const SnakeState *s,
    int16_t *board_v2_out,
    float *stall_frac_out
) {
    int n = v->n;
    int area = v->area;
    int dir = s->direction;
    int flipped = s->flipped;

    memset(board_v2_out, 0, (size_t)area * sizeof(int16_t));

    if (s->food_r >= 0 && s->length < area) {
        int fr, fc;
        rot_and_flip(n, dir, flipped, s->food_r, s->food_c, &fr, &fc);
        board_v2_out[fr * n + fc] = -1;
    }

    for (int i = 0; i < s->length; i++) {
        int pos = s->head_ptr + i;
        if (pos >= area) pos -= area;
        int rr, cc;
        rot_and_flip(n, dir, flipped, s->snake_r[pos], s->snake_c[pos], &rr, &cc);
        board_v2_out[rr * n + cc] = (int16_t)(s->length - i);
    }

    int lim = max_no_food(v, s);
    *stall_frac_out = (float)s->steps_since_food / (float)(lim + 1);
}

/* Write compact rotated/reflected board_u8, head_idx, length, and optional flood_u8.
 * board_u8 codes: 0=empty, 1=body(non-head), 2=head, 3=food
 */
static void write_obs_one(
    const VecSnake *v,
    const SnakeState *s,
    uint8_t *board_out,
    int32_t *head_idx_out,
    int16_t *length_out,
    uint8_t *flood_out /* may be NULL */
) {
    int n = v->n;
    int area = v->area;
    int dir = s->direction;
    int flipped = s->flipped;

    memset(board_out, 0, (size_t)area);

    int hr = s->snake_r[s->head_ptr];
    int hc = s->snake_c[s->head_ptr];

    /* Fill body segments */
    for (int i = 1; i < s->length; i++) {
        int pos = (s->head_ptr + i);
        if (pos >= area) pos -= area;
        int rr, cc;
        rot_and_flip(n, dir, flipped, s->snake_r[pos], s->snake_c[pos], &rr, &cc);
        board_out[rr * n + cc] = 1;
    }

    /* Head */
    int hrr, hcc;
    rot_and_flip(n, dir, flipped, hr, hc, &hrr, &hcc);
    board_out[hrr * n + hcc] = 2;
    *head_idx_out = (int32_t)(hrr * n + hcc);
    *length_out = (int16_t)s->length;

    /* Food */
    if (s->food_r >= 0) {
        int frr, fcc;
        rot_and_flip(n, dir, flipped, s->food_r, s->food_c, &frr, &fcc);
        board_out[frr * n + fcc] = 3;
    }

    /* Exact 4-connected BFS flood fill matching snake_env.py:_flood_fill_compute() */
    if (flood_out != NULL) {
        memset(flood_out, 0, (size_t)area);
        if (v->compute_flood) {
            uint8_t vis[MAX_CELLS];
            memset(vis, 0, (size_t)area);
            int queue[MAX_CELLS];
            int qh = 0, qt = 0;

            for (int d = 0; d < 4; d++) {
                int nr = hr + DR[d];
                int nc = hc + DC[d];
                if (nr >= 0 && nr < n && nc >= 0 && nc < n) {
                    int idx = nr * n + nc;
                    if (!s->occ[idx] && !vis[idx]) {
                        vis[idx] = 1;
                        queue[qt++] = idx;
                    }
                }
            }

            if (qt > 0) {
                /* Head is marked reachable iff at least one free neighbor exists */
                flood_out[hrr * n + hcc] = 1;
                while (qh < qt) {
                    int cur = queue[qh++];
                    int cr = cur / n;
                    int cc_raw = cur % n;
                    int rr, cc;
                    rot_and_flip(n, dir, flipped, cr, cc_raw, &rr, &cc);
                    flood_out[rr * n + cc] = 1;

                    for (int d = 0; d < 4; d++) {
                        int nr = cr + DR[d];
                        int nc = cc_raw + DC[d];
                        if (nr >= 0 && nr < n && nc >= 0 && nc < n) {
                            int nidx = nr * n + nc;
                            if (!s->occ[nidx] && !vis[nidx]) {
                                vis[nidx] = 1;
                                queue[qt++] = nidx;
                            }
                        }
                    }
                }
            }
        }
    }
}

static void reset_one_natural(const VecSnake *v, SnakeState *s) {
    int n = v->n;
    int area = v->area;
    memset(s->occ, 0, (size_t)area);
    s->head_ptr = 0;

    int center = n / 2;
    s->direction = (int)rng_randint(&s->rng, 4);
    int dr = DR[s->direction];
    int dc = DC[s->direction];
    s->length = 3;
    for (int i = 0; i < 3; i++) {
        int r = center - i * dr;
        int c = center - i * dc;
        if (r < 0) r = 0;
        if (r >= n) r = n - 1;
        if (c < 0) c = 0;
        if (c >= n) c = n - 1;
        s->snake_r[i] = (int16_t)r;
        s->snake_c[i] = (int16_t)c;
        s->occ[r * n + c] = 1;
    }
    s->is_curriculum = 0;

    place_food(v, s);
    s->steps_since_food = 0;
    s->score = 0;
    s->total_steps = 0;
    s->prev_phi = compute_phi(v, s);
    s->prev_tail_phi = compute_tail_phi(v, s);
    s->flipped = (v->flip_prob > 0.0f && rng_uniform(&s->rng) < (double)v->flip_prob) ? 1 : 0;
}

static void reset_one(const VecSnake *v, SnakeState *s) {
    int n = v->n;
    int area = v->area;
    if (v->curriculum_prob > 0.0f && v->num_cycles > 0 && rng_uniform(&s->rng) < (double)v->curriculum_prob) {
        memset(s->occ, 0, (size_t)area);
        s->head_ptr = 0;
        int min_len = (int)(v->curriculum_min_fill * (float)area);
        if (min_len < 3) min_len = 3;
        int max_len = (int)(v->curriculum_max_fill * (float)area);
        if (max_len > area - 1) max_len = area - 1;
        int target_len = min_len + (int)rng_randint(&s->rng, (uint32_t)(max_len - min_len + 1));

        int cyc_idx = (int)rng_randint(&s->rng, (uint32_t)v->num_cycles);
        int start_idx = (int)rng_randint(&s->rng, (uint32_t)area);

        s->length = target_len;
        for (int i = 0; i < target_len; i++) {
            int pos = (start_idx + i) % area;
            int r = v->cycles_r[cyc_idx][pos];
            int c = v->cycles_c[cyc_idx][pos];
            s->snake_r[i] = (int16_t)r;
            s->snake_c[i] = (int16_t)c;
            s->occ[r * n + c] = 1;
        }
        int dr = s->snake_r[0] - s->snake_r[1];
        int dc = s->snake_c[0] - s->snake_c[1];
        s->direction = 0;
        int found = 0;
        for (int d = 0; d < 4; d++) {
            if (DR[d] == dr && DC[d] == dc) {
                s->direction = d;
                found = 1;
                break;
            }
        }
        if (!found) {
            s->direction = (int)rng_randint(&s->rng, 4);
        }
        s->is_curriculum = 1;
        place_food(v, s);
        s->steps_since_food = 0;
        s->score = (s->length > 3) ? (s->length - 3) : 0;
        s->total_steps = 0;
        s->prev_phi = compute_phi(v, s);
        s->prev_tail_phi = compute_tail_phi(v, s);
        s->flipped = (v->flip_prob > 0.0f && rng_uniform(&s->rng) < (double)v->flip_prob) ? 1 : 0;
    } else {
        reset_one_natural(v, s);
    }
}

static void step_one(
    const VecSnake *v,
    SnakeState *s,
    int action,
    float *reward_out,
    uint8_t *done_out,
    uint8_t *reason_out,
    int32_t *ep_score_out,
    int32_t *ep_steps_out,
    uint8_t *ep_is_curr_out,
    int16_t *ep_len_out,
    int forced_food_r, /* < 0 means sample via PRNG */
    int forced_food_c,
    int do_auto_reset
) {
    int n = v->n;
    int area = v->area;

    if (s->flipped) {
        if (action == 0) action = 2;
        else if (action == 2) action = 0;
    }

    s->total_steps++;

    int delta = action - 1; /* 0->-1, 1->0, 2->+1 */
    int new_dir = (s->direction + delta + 4) % 4;
    s->direction = new_dir;

    int hr = s->snake_r[s->head_ptr];
    int hc = s->snake_c[s->head_ptr];
    int nr = hr + DR[new_dir];
    int nc = hc + DC[new_dir];

    int terminated = 0;
    float base_reward = 0.0f;
    uint8_t reason = REASON_NONE;

    int tail_pos = s->head_ptr + s->length - 1;
    if (tail_pos >= area) tail_pos -= area;
    int tr = s->snake_r[tail_pos];
    int tc = s->snake_c[tail_pos];

    if (nr < 0 || nr >= n || nc < 0 || nc >= n) {
        terminated = 1;
        base_reward = v->collision_penalty;
        reason = REASON_WALL;
    } else if (s->occ[nr * n + nc]) {
        if (!(nr == tr && nc == tc) || (nr == s->food_r && nc == s->food_c)) {
            terminated = 1;
            base_reward = v->collision_penalty;
            reason = REASON_SELF;
        }
    }

    if (!terminated) {
        if (nr == s->food_r && nc == s->food_c) {
            int new_head_ptr = s->head_ptr - 1;
            if (new_head_ptr < 0) new_head_ptr += area;
            s->head_ptr = new_head_ptr;
            s->snake_r[new_head_ptr] = (int16_t)nr;
            s->snake_c[new_head_ptr] = (int16_t)nc;
            s->occ[nr * n + nc] = 1;
            s->length++;
            s->score++;
            s->steps_since_food = 0;
            base_reward = 1.0f;

            if (s->length >= area) {
                terminated = 1;
                reason = REASON_WIN;
                s->food_r = -1;
                s->food_c = -1;
            } else {
                if (forced_food_r >= 0) {
                    s->food_r = forced_food_r;
                    s->food_c = forced_food_c;
                } else {
                    place_food(v, s);
                }
            }
        } else {
            /* Pop old tail first, then push new head (safe if new_head == old_tail) */
            s->occ[tr * n + tc] = 0;
            int new_head_ptr = s->head_ptr - 1;
            if (new_head_ptr < 0) new_head_ptr += area;
            s->head_ptr = new_head_ptr;
            s->snake_r[new_head_ptr] = (int16_t)nr;
            s->snake_c[new_head_ptr] = (int16_t)nc;
            s->occ[nr * n + nc] = 1;
            s->steps_since_food++;
        }
    }

    if (!terminated && s->steps_since_food > max_no_food(v, s)) {
        terminated = 1;
        base_reward += v->stall_penalty;
        reason = REASON_STALL;
    }

    float r_shape = 0.0f;
    if (!terminated) {
        float phi = compute_phi(v, s);
        r_shape = v->gamma * phi - s->prev_phi;
        s->prev_phi = phi;

        if (v->tail_safety_pbrs != 0.0f) {
            float phi_tail = compute_tail_phi(v, s);
            r_shape += v->gamma * phi_tail - s->prev_tail_phi;
            s->prev_tail_phi = phi_tail;
        }
    }

    float reward;
    if (terminated && reason != REASON_WIN) {
        reward = base_reward;
    } else {
        reward = base_reward + r_shape;
    }

    *reward_out = reward;
    *done_out = (uint8_t)terminated;
    *reason_out = reason;
    *ep_score_out = s->score;
    *ep_steps_out = s->total_steps;
    *ep_is_curr_out = (uint8_t)s->is_curriculum;
    *ep_len_out = (int16_t)s->length;

    if (terminated && do_auto_reset) {
        reset_one(v, s);
    }
}

/* ==================== Exported C API ==================== */

VecSnake *vec_create(
    int num_envs,
    int n,
    float gamma,
    float alpha,
    float stall_penalty,
    float curriculum_prob,
    float curriculum_min_fill,
    float curriculum_max_fill,
    float flip_prob,
    int auto_reset,
    int compute_flood,
    int max_no_food_override,
    uint64_t seed
) {
    if (n <= 0 || n > MAX_N || num_envs <= 0) return NULL;
    VecSnake *v = (VecSnake *)calloc(1, sizeof(VecSnake));
    if (!v) return NULL;
    v->num_envs = num_envs;
    v->n = n;
    v->area = n * n;
    v->gamma = gamma;
    v->alpha = alpha;
    v->collision_penalty = -1.0f;
    v->stall_penalty = stall_penalty;
    v->curriculum_prob = curriculum_prob;
    v->curriculum_min_fill = curriculum_min_fill;
    v->curriculum_max_fill = curriculum_max_fill;
    v->flip_prob = flip_prob;
    v->auto_reset = auto_reset;
    v->compute_flood = compute_flood;
    v->max_no_food_override = max_no_food_override;

    build_cycles(v);

    v->envs = (SnakeState *)calloc((size_t)num_envs, sizeof(SnakeState));
    if (!v->envs) {
        free(v);
        return NULL;
    }
    for (int i = 0; i < num_envs; i++) {
        rng_seed(&v->envs[i].rng, seed + (uint64_t)i * 0x9e3779b97f4a7c15ULL + 1ULL);
    }
    return v;
}

void vec_set_collision_penalty(VecSnake *v, float collision_penalty) {
    if (v) v->collision_penalty = collision_penalty;
}

void vec_destroy(VecSnake *v) {
    if (!v) return;
    free(v->envs);
    free(v->opening_steps_left);
    free(v->hist_buf);
    free(v->hist_pos);
    free(v->hist_count);
    free(v->ep_free_pushes);
    free(v->ep_nearmiss_pushes);
    free(v->repair_steps_left);
    free(v->repair_active);
    free(v->repair_origin);
    free(v->repair_ate);
    free(v->repair_start_score);
    free(v->free_pool);
    free(v->trap_pool);
    free(v->stall_pool);
    free(v->nearmiss_pool);
    free(v->cfpi_states);
    free(v->cfpi_kinds);
    free(v->cfpi_safe_masks);
    free(v->cfpi_incidents);
    free(v->ep_cfpi_blunder_pushes);
    free(v);
}

void vec_reset_all(
    VecSnake *v,
    uint8_t *boards_out,
    int32_t *head_idx_out,
    int16_t *length_out,
    uint8_t *flood_out
) {
    int num_envs = v->num_envs;
    int area = v->area;
    int num_opening = v->num_opening_lanes;
    int num_normal = num_envs - v->num_repair_lanes - num_opening;
    int opening_end = num_normal + num_opening;
    #pragma omp parallel for schedule(static) if(num_envs >= 64)
    for (int i = 0; i < num_envs; i++) {
        if (num_opening > 0 && i >= num_normal && i < opening_end) {
            reset_one_natural(v, &v->envs[i]);
            v->opening_steps_left[i] = v->opening_max_steps;
        } else {
            reset_one(v, &v->envs[i]);
        }
        write_obs_one(
            v,
            &v->envs[i],
            boards_out + (size_t)i * area,
            head_idx_out + i,
            length_out + i,
            flood_out ? (flood_out + (size_t)i * area) : NULL
        );
    }
    if (v->hist_buf && v->hist_pos && v->hist_count && v->num_repair_lanes == 0) {
        memset(v->hist_pos, 0, (size_t)num_envs * sizeof(int));
        memset(v->hist_count, 0, (size_t)num_envs * sizeof(int));
    }
    if (v->num_repair_lanes > 0) {
        for (int i = 0; i < num_normal; i++) {
            v->hist_pos[i] = 0;
            v->hist_count[i] = 0;
            v->ep_free_pushes[i] = 0;
            v->ep_nearmiss_pushes[i] = 0;
            if (v->ep_cfpi_blunder_pushes) v->ep_cfpi_blunder_pushes[i] = 0;
        }
        v->cfpi_count = 0;
        for (int i = 0; i < num_envs; i++) {
            v->repair_steps_left[i] = v->repair_max_steps;
            v->repair_active[i] = 0;
            v->repair_origin[i] = 0;
            v->repair_ate[i] = 0;
            v->repair_start_score[i] = v->envs[i].score;
        }
    }
}

void vec_step(
    VecSnake *v,
    const int32_t *actions,
    uint8_t *boards_out,
    int32_t *head_idx_out,
    int16_t *length_out,
    uint8_t *flood_out,
    float *rewards_out,
    uint8_t *dones_out,
    uint8_t *reasons_out,
    int32_t *ep_scores_out,
    int32_t *ep_steps_out,
    uint8_t *ep_is_curr_out,
    int16_t *ep_lens_out
) {
    int num_envs = v->num_envs;
    int area = v->area;
    #pragma omp parallel for schedule(static) if(num_envs >= 64)
    for (int i = 0; i < num_envs; i++) {
        step_one(
            v,
            &v->envs[i],
            actions[i],
            rewards_out + i,
            dones_out + i,
            reasons_out + i,
            ep_scores_out + i,
            ep_steps_out + i,
            ep_is_curr_out + i,
            ep_lens_out + i,
            -1,
            -1,
            v->auto_reset
        );
        write_obs_one(
            v,
            &v->envs[i],
            boards_out + (size_t)i * area,
            head_idx_out + i,
            length_out + i,
            flood_out ? (flood_out + (size_t)i * area) : NULL
        );
    }
}

/* Parity-testing helpers (single env index) */
void vec_set_state(
    VecSnake *v,
    int env_idx,
    const int16_t *snake_r,
    const int16_t *snake_c,
    int length,
    int direction,
    int food_r,
    int food_c,
    int steps_since_food,
    int score,
    int total_steps,
    int flipped,
    uint8_t *board_out,
    int32_t *head_idx_out,
    int16_t *length_out,
    uint8_t *flood_out
) {
    SnakeState *s = &v->envs[env_idx];
    int n = v->n;
    int area = v->area;
    memset(s->occ, 0, (size_t)area);
    s->head_ptr = 0;
    s->length = length;
    for (int i = 0; i < length; i++) {
        s->snake_r[i] = snake_r[i];
        s->snake_c[i] = snake_c[i];
        s->occ[snake_r[i] * n + snake_c[i]] = 1;
    }
    s->direction = direction;
    s->food_r = food_r;
    s->food_c = food_c;
    s->steps_since_food = steps_since_food;
    s->score = score;
    s->total_steps = total_steps;
    s->flipped = flipped;
    s->is_curriculum = 0;
    s->prev_phi = compute_phi(v, s);
    s->prev_tail_phi = compute_tail_phi(v, s);
    write_obs_one(v, s, board_out, head_idx_out, length_out, flood_out);
}

void vec_step_one_forced_food(
    VecSnake *v,
    int env_idx,
    int action,
    int forced_food_r,
    int forced_food_c,
    uint8_t *board_out,
    int32_t *head_idx_out,
    int16_t *length_out,
    uint8_t *flood_out,
    float *reward_out,
    uint8_t *done_out,
    uint8_t *reason_out,
    int32_t *ep_score_out,
    int32_t *ep_steps_out
) {
    uint8_t is_curr = 0;
    int16_t ep_len = 0;
    step_one(
        v,
        &v->envs[env_idx],
        action,
        reward_out,
        done_out,
        reason_out,
        ep_score_out,
        ep_steps_out,
        &is_curr,
        &ep_len,
        forced_food_r,
        forced_food_c,
        v->auto_reset
    );
    write_obs_one(v, &v->envs[env_idx], board_out, head_idx_out, length_out, flood_out);
}

void vec_set_tail_safety_pbrs(VecSnake *v, float coef, float min_fill) {
    if (!v) return;
    v->tail_safety_pbrs = coef;
    v->tail_safety_pbrs_min_fill = min_fill;
}

void vec_get_safe_actions(const VecSnake *v, uint8_t *safe_out) {
    /* Write 3-bit 1-step survival mask (0=left, 1=straight, 2=right in agent action space)
     * per env: 1 iff stepping in that direction survives 1 tick (including vacating tail). */
    int num_envs = v->num_envs;
    int n = v->n;
    int area = v->area;
    for (int i = 0; i < num_envs; i++) {
        const SnakeState *s = &v->envs[i];
        int hr = s->snake_r[s->head_ptr];
        int hc = s->snake_c[s->head_ptr];
        int tail_pos = s->head_ptr + s->length - 1;
        if (tail_pos >= area) tail_pos -= area;
        int tr = s->snake_r[tail_pos];
        int tc = s->snake_c[tail_pos];
        uint8_t *out = safe_out + (size_t)i * 3;
        for (int a = 0; a < 3; a++) {
            int act = s->flipped ? (2 - a) : a;
            int nd = (s->direction + (act - 1) + 4) % 4;
            int nr = hr + DR[nd];
            int nc = hc + DC[nd];
            uint8_t safe = 1;
            if (nr < 0 || nr >= n || nc < 0 || nc >= n) {
                safe = 0;
            } else if (s->occ[nr * n + nc]) {
                if (!(nr == tr && nc == tc) || (nr == s->food_r && nc == s->food_c)) {
                    safe = 0;
                }
            }
            out[a] = safe;
        }
    }
}

void vec_get_successor_tail_reachable(const VecSnake *v, uint8_t *valid_out, uint8_t *reach_out) {
    /* For each env and each policy-frame action a in {0=left, 1=straight, 2=right}:
     *   valid_out[i*3 + a] = 1 iff stepping in direction a survives 1 tick and is non-terminal (not win/stall).
     *   reach_out[i*3 + a] = 1 iff valid and successor head can 4-neighbor BFS-reach successor tail
     *                        through empty cells (or is directly 4-adjacent to successor tail).
     * Does NOT mutate environment state or RNG. */
    int num_envs = v->num_envs;
    int n = v->n;
    int area = v->area;
    uint8_t vis[MAX_CELLS];
    int16_t qr[MAX_CELLS], qc[MAX_CELLS];

    for (int i = 0; i < num_envs; i++) {
        const SnakeState *s = &v->envs[i];
        int hr = s->snake_r[s->head_ptr];
        int hc = s->snake_c[s->head_ptr];
        int tail_pos = s->head_ptr + s->length - 1;
        if (tail_pos >= area) tail_pos -= area;
        int tr = s->snake_r[tail_pos];
        int tc = s->snake_c[tail_pos];

        int penult_pos = s->head_ptr + s->length - 2;
        if (penult_pos < 0) penult_pos += area;
        if (penult_pos >= area) penult_pos -= area;
        int pr = (s->length >= 2) ? s->snake_r[penult_pos] : tr;
        int pc = (s->length >= 2) ? s->snake_c[penult_pos] : tc;

        int stall_lim = max_no_food(v, s);
        uint8_t *v_out = valid_out + (size_t)i * 3;
        uint8_t *r_out = reach_out + (size_t)i * 3;

        for (int a = 0; a < 3; a++) {
            int act = s->flipped ? (2 - a) : a;
            int nd = (s->direction + (act - 1) + 4) % 4;
            int nr = hr + DR[nd];
            int nc = hc + DC[nd];

            if (nr < 0 || nr >= n || nc < 0 || nc >= n) {
                v_out[a] = 0;
                r_out[a] = 0;
                continue;
            }
            int ate = (nr == s->food_r && nc == s->food_c) ? 1 : 0;
            if (s->occ[nr * n + nc]) {
                if (!(nr == tr && nc == tc) || ate) {
                    v_out[a] = 0;
                    r_out[a] = 0;
                    continue;
                }
            }
            /* Mask terminal win and terminal stall successors */
            if (ate && (s->length + 1 >= area)) {
                v_out[a] = 0;
                r_out[a] = 0;
                continue;
            }
            if (!ate && (s->steps_since_food + 1 > stall_lim)) {
                v_out[a] = 0;
                r_out[a] = 0;
                continue;
            }

            v_out[a] = 1;
            int succ_len = ate ? (s->length + 1) : s->length;
            if (succ_len < 2) {
                r_out[a] = 1;
                continue;
            }
            int str = ate ? tr : pr;
            int stc = ate ? tc : pc;
            if (abs(str - nr) + abs(stc - nc) == 1) {
                r_out[a] = 1;
                continue;
            }

            memset(vis, 0, (size_t)area);
            int qh = 0, qt = 0;
            vis[nr * n + nc] = 1;
            qr[qt] = (int16_t)nr;
            qc[qt] = (int16_t)nc;
            qt++;
            uint8_t found = 0;
            while (qh < qt) {
                int r = qr[qh], c = qc[qh];
                qh++;
                for (int d = 0; d < 4; d++) {
                    int rr = r + DR[d];
                    int cc = c + DC[d];
                    if (rr < 0 || rr >= n || cc < 0 || cc >= n) continue;
                    if (rr == str && cc == stc) {
                        found = 1;
                        qh = qt;
                        break;
                    }
                    int idx = rr * n + cc;
                    if (vis[idx]) continue;
                    if (s->occ[idx] && !(!ate && rr == tr && cc == tc)) continue;
                    vis[idx] = 1;
                    qr[qt] = (int16_t)rr;
                    qc[qt] = (int16_t)cc;
                    qt++;
                }
            }
            r_out[a] = found;
        }
    }
}

/* ==================== Training-Only Pre-Failure Snapshot & Repair Buffer ==================== */

static inline void compute_action_masks(
    const VecSnake *v,
    const SnakeState *s,
    int *safe_mask_out,
    int *free_mask_out
) {
    int n = v->n;
    int area = v->area;
    int hr = s->snake_r[s->head_ptr];
    int hc = s->snake_c[s->head_ptr];
    int tail_pos = s->head_ptr + s->length - 1;
    if (tail_pos >= area) tail_pos -= area;
    int tr = s->snake_r[tail_pos];
    int tc = s->snake_c[tail_pos];
    int sm = 0;
    int fm = 0;
    for (int a = 0; a < 3; a++) {
        int act = s->flipped ? (2 - a) : a;
        int nd = (s->direction + (act - 1) + 4) % 4;
        int nr = hr + DR[nd];
        int nc = hc + DC[nd];
        if (nr < 0 || nr >= n || nc < 0 || nc >= n) continue;
        if (!s->occ[nr * n + nc]) {
            sm |= (1 << a);
            fm |= (1 << a);
        } else if (nr == tr && nc == tc && !(nr == s->food_r && nc == s->food_c)) {
            sm |= (1 << a);
        }
    }
    *safe_mask_out = sm;
    *free_mask_out = fm;
}

static inline int popcount3(int m) {
    return (m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1);
}

static inline void pool_push(StatePool *p, const SnakeState *s, int area) {
    int band = (s->length * REPAIR_FILL_BANDS) / area;
    if (band < 0) band = 0;
    if (band >= REPAIR_FILL_BANDS) band = REPAIR_FILL_BANDS - 1;
    int idx = p->head[band];
    p->slots[band][idx] = *s;
    p->head[band] = (idx + 1) % REPAIR_BAND_CAP;
    if (p->count[band] < REPAIR_BAND_CAP) p->count[band]++;
    p->total_pushed++;
}

static inline int pool_total_count(const StatePool *p) {
    int tot = 0;
    for (int b = 0; b < REPAIR_FILL_BANDS; b++) tot += p->count[b];
    return tot;
}

static inline int pool_sample_ex(
    const StatePool *p,
    Rng *rng,
    int min_pool_size,
    float late_weight,
    SnakeState *out,
    int *band_out
) {
    if (!p) return 0;
    if (min_pool_size > 0 && pool_total_count(p) < min_pool_size) return 0;
    int non_empty[REPAIR_FILL_BANDS];
    int nb = 0;
    for (int b = 0; b < REPAIR_FILL_BANDS; b++) {
        if (p->count[b] > 0) non_empty[nb++] = b;
    }
    if (nb == 0) return 0;
    int band = -1;
    if (late_weight > 0.0f && rng_uniform(rng) < (double)late_weight) {
        int has8 = (p->count[8] > 0);
        int has9 = (p->count[9] > 0);
        if (has8 && has9) {
            band = (rng_uniform(rng) < 0.30) ? 8 : 9;
        } else if (has9) {
            band = 9;
        } else if (has8) {
            band = 8;
        }
    }
    if (band < 0) {
        band = non_empty[rng_randint(rng, (uint32_t)nb)];
    }
    int idx = (int)rng_randint(rng, (uint32_t)p->count[band]);
    *out = p->slots[band][idx];
    if (band_out) *band_out = band;
    return 1;
}

static inline int pool_sample(const StatePool *p, Rng *rng, SnakeState *out) {
    return pool_sample_ex(p, rng, 0, 0.0f, out, NULL);
}

int vec_state_bytes(void) {
    return (int)sizeof(SnakeState);
}

void vec_snapshot_state(const VecSnake *v, int env_idx, uint8_t *out_bytes) {
    memcpy(out_bytes, &v->envs[env_idx], sizeof(SnakeState));
}

void vec_restore_state(
    VecSnake *v,
    int env_idx,
    const uint8_t *in_bytes,
    uint8_t *board_out,
    int32_t *head_idx_out,
    int16_t *length_out,
    uint8_t *flood_out
) {
    memcpy(&v->envs[env_idx], in_bytes, sizeof(SnakeState));
    write_obs_one(v, &v->envs[env_idx], board_out, head_idx_out, length_out, flood_out);
}

int vec_enable_repair_buffer_ex(
    VecSnake *v,
    int num_free_lanes,
    int num_trap_lanes,
    int num_stall_lanes,
    int num_nearmiss_lanes,
    int repair_max_steps,
    float nearmiss_margin
) {
    int total = num_free_lanes + num_trap_lanes + num_stall_lanes;
    if (!v || total <= 0 || total >= v->num_envs || repair_max_steps <= 0 ||
        num_free_lanes < 0 || num_trap_lanes < 0 || num_stall_lanes < 0 ||
        num_nearmiss_lanes < 0 || num_nearmiss_lanes > num_free_lanes) {
        return -1;
    }
    int num_normal = v->num_envs - total;
    v->num_repair_lanes = total;
    v->num_repair_free = num_free_lanes;
    v->num_repair_nearmiss = num_nearmiss_lanes;
    v->num_repair_trap = num_trap_lanes;
    v->num_repair_stall = num_stall_lanes;
    v->repair_max_steps = repair_max_steps;
    v->hist_len = REPAIR_HIST_LEN;
    v->nearmiss_margin = nearmiss_margin;

    v->hist_buf = (SnakeState *)calloc((size_t)num_normal * (size_t)v->hist_len, sizeof(SnakeState));
    v->hist_pos = (int *)calloc((size_t)num_normal, sizeof(int));
    v->hist_count = (int *)calloc((size_t)num_normal, sizeof(int));
    v->ep_free_pushes = (int *)calloc((size_t)num_normal, sizeof(int));
    v->ep_nearmiss_pushes = (int *)calloc((size_t)num_normal, sizeof(int));
    v->repair_steps_left = (int *)calloc((size_t)v->num_envs, sizeof(int));
    v->repair_active = (uint8_t *)calloc((size_t)v->num_envs, sizeof(uint8_t));
    v->repair_origin = (uint8_t *)calloc((size_t)v->num_envs, sizeof(uint8_t));
    v->repair_ate = (uint8_t *)calloc((size_t)v->num_envs, sizeof(uint8_t));
    v->repair_start_score = (int *)calloc((size_t)v->num_envs, sizeof(int));
    v->free_pool = (StatePool *)calloc(1, sizeof(StatePool));
    v->trap_pool = (StatePool *)calloc(1, sizeof(StatePool));
    v->stall_pool = (StatePool *)calloc(1, sizeof(StatePool));
    v->nearmiss_pool = (StatePool *)calloc(1, sizeof(StatePool));
    if (!v->hist_buf || !v->hist_pos || !v->hist_count || !v->ep_free_pushes || !v->ep_nearmiss_pushes ||
        !v->repair_steps_left || !v->repair_active || !v->repair_origin || !v->repair_ate ||
        !v->repair_start_score || !v->free_pool || !v->trap_pool || !v->stall_pool || !v->nearmiss_pool) {
        return -2;
    }
    for (int i = 0; i < v->num_envs; i++) {
        v->repair_steps_left[i] = repair_max_steps;
    }
    return 0;
}

int vec_enable_repair_buffer(VecSnake *v, int num_repair_lanes, int repair_max_steps) {
    int nf = num_repair_lanes / 2;
    int nt = num_repair_lanes - nf;
    return vec_enable_repair_buffer_ex(v, nf, nt, 0, 0, repair_max_steps, 0.0f);
}

int vec_enable_opening_lanes(VecSnake *v, int num_opening_lanes, int target_score, int max_steps) {
    if (!v || num_opening_lanes <= 0 || num_opening_lanes + v->num_repair_lanes >= v->num_envs ||
        target_score <= 0 || max_steps <= 0) {
        return -1;
    }
    free(v->opening_steps_left);
    v->opening_steps_left = (int *)calloc((size_t)v->num_envs, sizeof(int));
    if (!v->opening_steps_left) return -2;
    v->num_opening_lanes = num_opening_lanes;
    v->opening_target_score = target_score;
    v->opening_max_steps = max_steps;
    for (int i = 0; i < v->num_envs; i++) {
        v->opening_steps_left[i] = max_steps;
    }
    return 0;
}

void vec_get_opening_stats(VecSnake *v, uint64_t *out4) {
    if (!v || !out4) return;
    out4[0] = v->opening_segs_done;
    out4[1] = v->opening_segs_reached;
    out4[2] = v->opening_segs_collided;
    out4[3] = v->opening_segs_stalled;
}

void vec_set_repair_choice_mode(VecSnake *v, int mode) {
    if (v) v->repair_choice_mode = mode ? 1 : 0;
}

void vec_set_repair_sampling(VecSnake *v, int min_pool_size, float late_weight) {
    if (!v) return;
    v->repair_min_pool_size = (min_pool_size > 0) ? min_pool_size : 0;
    if (late_weight < 0.0f) late_weight = 0.0f;
    if (late_weight > 1.0f) late_weight = 1.0f;
    v->repair_late_weight = late_weight;
}

void vec_get_trap_band_stats(const VecSnake *v, uint64_t *counts_out10, uint64_t *draws_out10) {
    if (!v) return;
    for (int b = 0; b < REPAIR_FILL_BANDS; b++) {
        if (counts_out10) counts_out10[b] = v->trap_pool ? (uint64_t)v->trap_pool->count[b] : 0ULL;
        if (draws_out10) draws_out10[b] = v->trap_band_draws[b];
    }
}

int vec_enable_cfpi_capture(VecSnake *v, int cap) {
    if (!v || v->num_repair_lanes <= 0 || cap <= 0) return -1;
    int num_normal = v->num_envs - v->num_repair_lanes;
    /* Extend history buffer to 512 steps for trap (256) and stall (384) predecessor capture */
    int new_hist_len = 512;
    SnakeState *new_hb = (SnakeState *)calloc((size_t)num_normal * (size_t)new_hist_len, sizeof(SnakeState));
    if (!new_hb) return -2;
    free(v->hist_buf);
    v->hist_buf = new_hb;
    v->hist_len = new_hist_len;
    memset(v->hist_pos, 0, (size_t)num_normal * sizeof(int));
    memset(v->hist_count, 0, (size_t)num_normal * sizeof(int));

    free(v->cfpi_states);
    free(v->cfpi_kinds);
    free(v->cfpi_safe_masks);
    free(v->cfpi_incidents);
    free(v->ep_cfpi_blunder_pushes);
    v->cfpi_states = (SnakeState *)calloc((size_t)cap, sizeof(SnakeState));
    v->cfpi_kinds = (uint8_t *)calloc((size_t)cap, sizeof(uint8_t));
    v->cfpi_safe_masks = (uint8_t *)calloc((size_t)cap, sizeof(uint8_t));
    v->cfpi_incidents = (uint64_t *)calloc((size_t)cap, sizeof(uint64_t));
    v->ep_cfpi_blunder_pushes = (int *)calloc((size_t)num_normal, sizeof(int));
    if (!v->cfpi_states || !v->cfpi_kinds || !v->cfpi_safe_masks || !v->cfpi_incidents || !v->ep_cfpi_blunder_pushes) {
        return -3;
    }
    v->cfpi_enabled = 1;
    v->cfpi_cap = cap;
    v->cfpi_count = 0;
    v->cfpi_next_incident = 1ULL;
    return 0;
}

static inline void cfpi_push(VecSnake *v, const SnakeState *s, uint8_t kind, uint8_t safe_mask, uint64_t inc_id) {
    if (!v->cfpi_enabled || v->cfpi_count >= v->cfpi_cap) return;
    int idx = v->cfpi_count++;
    v->cfpi_states[idx] = *s;
    v->cfpi_kinds[idx] = kind;
    v->cfpi_safe_masks[idx] = safe_mask;
    v->cfpi_incidents[idx] = inc_id;
}

int vec_drain_cfpi_captures(
    VecSnake *v,
    uint8_t *states_out,
    uint8_t *kinds_out,
    uint8_t *safe_masks_out,
    uint64_t *incidents_out,
    int max_out
) {
    if (!v || !v->cfpi_enabled) return 0;
    int n = v->cfpi_count;
    if (n > max_out) n = max_out;
    if (n > 0) {
        memcpy(states_out, v->cfpi_states, (size_t)n * sizeof(SnakeState));
        memcpy(kinds_out, v->cfpi_kinds, (size_t)n * sizeof(uint8_t));
        memcpy(safe_masks_out, v->cfpi_safe_masks, (size_t)n * sizeof(uint8_t));
        memcpy(incidents_out, v->cfpi_incidents, (size_t)n * sizeof(uint64_t));
    }
    v->cfpi_count = 0;
    return n;
}

void vec_restore_states_batch_v2(
    VecSnake *v,
    const uint8_t *states_in,
    const uint8_t *flip_toggle,
    int count,
    int16_t *boards_v2_out,
    int32_t *head_idx_out,
    int16_t *lengths_out,
    float *stall_frac_out,
    uint8_t *safe_masks_out
) {
    int n = v->n;
    int area = v->area;
    if (count > v->num_envs) count = v->num_envs;
    #pragma omp parallel for schedule(static) if(count >= 64)
    for (int i = 0; i < count; i++) {
        SnakeState *s = &v->envs[i];
        memcpy(s, states_in + (size_t)i * sizeof(SnakeState), sizeof(SnakeState));
        if (flip_toggle && flip_toggle[i]) {
            s->flipped ^= 1;
        }
        write_obs_v2_one(v, s, boards_v2_out + (size_t)i * area, stall_frac_out + i);
        int hrr, hcc;
        rot_and_flip(n, s->direction, s->flipped, s->snake_r[s->head_ptr], s->snake_c[s->head_ptr], &hrr, &hcc);
        head_idx_out[i] = (int32_t)(hrr * n + hcc);
        lengths_out[i] = (int16_t)s->length;
        if (safe_masks_out) {
            int sm = 0, fm = 0;
            compute_action_masks(v, s, &sm, &fm);
            safe_masks_out[i] = (uint8_t)sm;
        }
    }
}

void vec_step_masked_v2(
    VecSnake *v,
    const int32_t *actions,
    const uint8_t *active_mask,
    int count,
    int16_t *boards_v2_out,
    int32_t *head_idx_out,
    int16_t *lengths_out,
    float *stall_frac_out,
    uint8_t *done_out,
    uint8_t *reason_out,
    uint8_t *ate_out
) {
    int n = v->n;
    int area = v->area;
    if (count > v->num_envs) count = v->num_envs;
    #pragma omp parallel for schedule(static) if(count >= 64)
    for (int i = 0; i < count; i++) {
        if (!active_mask[i]) {
            done_out[i] = 0;
            reason_out[i] = REASON_NONE;
            ate_out[i] = 0;
            continue;
        }
        SnakeState *s = &v->envs[i];
        int old_score = s->score;
        float rew_tmp = 0.0f;
        int32_t sc_tmp = 0, st_tmp = 0;
        uint8_t curr_tmp = 0;
        int16_t len_tmp = 0;
        step_one(
            v, s, actions[i],
            &rew_tmp, done_out + i, reason_out + i,
            &sc_tmp, &st_tmp, &curr_tmp, &len_tmp,
            -1, -1, 0
        );
        ate_out[i] = (s->score > old_score) ? 1 : 0;
        if (!done_out[i]) {
            write_obs_v2_one(v, s, boards_v2_out + (size_t)i * area, stall_frac_out + i);
            int hrr, hcc;
            rot_and_flip(n, s->direction, s->flipped, s->snake_r[s->head_ptr], s->snake_c[s->head_ptr], &hrr, &hcc);
            head_idx_out[i] = (int32_t)(hrr * n + hcc);
            lengths_out[i] = (int16_t)s->length;
        }
    }
}

void vec_reseed_state_rng(uint8_t *state_bytes, uint64_t new_seed) {
    SnakeState *s = (SnakeState *)state_bytes;
    rng_seed(&s->rng, new_seed);
}

void vec_get_safe_masks_batch(const VecSnake *v, uint8_t *safe_masks_out) {
    int num_envs = v->num_envs;
    for (int i = 0; i < num_envs; i++) {
        int sm = 0, fm = 0;
        compute_action_masks(v, &v->envs[i], &sm, &fm);
        safe_masks_out[i] = (uint8_t)sm;
    }
}

int vec_enable_harvest_history(VecSnake *v, int hist_len) {
    if (!v || hist_len <= 1) return -1;
    free(v->hist_buf);
    free(v->hist_pos);
    free(v->hist_count);
    v->hist_buf = (SnakeState *)calloc((size_t)v->num_envs * (size_t)hist_len, sizeof(SnakeState));
    v->hist_pos = (int *)calloc((size_t)v->num_envs, sizeof(int));
    v->hist_count = (int *)calloc((size_t)v->num_envs, sizeof(int));
    if (!v->hist_buf || !v->hist_pos || !v->hist_count) return -2;
    v->hist_len = hist_len;
    return 0;
}

void vec_step_harvest_v2(
    VecSnake *v,
    const int32_t *actions,
    const uint8_t *active_mask,
    int count,
    int16_t *boards_v2_out,
    int32_t *head_idx_out,
    int16_t *lengths_out,
    float *stall_frac_out,
    uint8_t *safe_masks_out,
    uint8_t *done_out,
    uint8_t *reason_out,
    uint8_t *ate_out,
    int32_t *scores_out,
    int32_t *steps_out
) {
    int n = v->n;
    int area = v->area;
    int hlen = v->hist_len;
    if (count > v->num_envs) count = v->num_envs;
    #pragma omp parallel for schedule(static) if(count >= 64)
    for (int i = 0; i < count; i++) {
        if (!active_mask[i]) {
            done_out[i] = 0;
            reason_out[i] = REASON_NONE;
            ate_out[i] = 0;
            continue;
        }
        SnakeState *s = &v->envs[i];
        /* Record pre-step state into circular history */
        if (v->hist_buf && hlen > 0) {
            int hp = v->hist_pos[i];
            v->hist_buf[(size_t)i * (size_t)hlen + hp] = *s;
            v->hist_pos[i] = (hp + 1) % hlen;
            if (v->hist_count[i] < hlen) v->hist_count[i]++;
        }
        int old_score = s->score;
        float rew_tmp = 0.0f;
        int32_t sc_tmp = 0, st_tmp = 0;
        uint8_t curr_tmp = 0;
        int16_t len_tmp = 0;
        step_one(
            v, s, actions[i],
            &rew_tmp, done_out + i, reason_out + i,
            &sc_tmp, &st_tmp, &curr_tmp, &len_tmp,
            -1, -1, 0
        );
        ate_out[i] = (s->score > old_score) ? 1 : 0;
        scores_out[i] = done_out[i] ? sc_tmp : s->score;
        steps_out[i] = done_out[i] ? st_tmp : s->total_steps;
        if (!done_out[i]) {
            write_obs_v2_one(v, s, boards_v2_out + (size_t)i * area, stall_frac_out + i);
            int hrr, hcc;
            rot_and_flip(n, s->direction, s->flipped, s->snake_r[s->head_ptr], s->snake_c[s->head_ptr], &hrr, &hcc);
            head_idx_out[i] = (int32_t)(hrr * n + hcc);
            lengths_out[i] = (int16_t)s->length;
            if (safe_masks_out) {
                int sm = 0, fm = 0;
                compute_action_masks(v, s, &sm, &fm);
                safe_masks_out[i] = (uint8_t)sm;
            }
        }
    }
}

int vec_extract_harvest_roots(
    const VecSnake *v,
    int env_idx,
    uint8_t *states_out,
    int32_t *dists_out,
    uint8_t *bands_out,
    uint8_t *safe_masks_out,
    int max_out
) {
    if (!v || !v->hist_buf || env_idx < 0 || env_idx >= v->num_envs) return 0;
    int hc = v->hist_count[env_idx];
    if (hc <= 0) return 0;
    int hlen = v->hist_len;
    int latest = (v->hist_pos[env_idx] - 1 + hlen) % hlen;
    int out_n = 0;

    /* Helper macro to emit one state */
    #define EMIT_ROOT(d_val, band_val, sm_val, ptr_s) do { \
        if (out_n < max_out) { \
            memcpy(states_out + (size_t)out_n * sizeof(SnakeState), (ptr_s), sizeof(SnakeState)); \
            dists_out[out_n] = (int32_t)(d_val); \
            bands_out[out_n] = (uint8_t)(band_val); \
            safe_masks_out[out_n] = (uint8_t)(sm_val); \
            out_n++; \
        } \
    } while (0)

    /* 0. Terminal state (d = 0) if immediate blunder (sm != 0) */
    const SnakeState *term_s = &v->hist_buf[(size_t)env_idx * (size_t)hlen + latest];
    int tsm = 0, tfm = 0;
    compute_action_masks(v, term_s, &tsm, &tfm);
    if (tsm != 0) {
        EMIT_ROOT(0, 0, tsm, term_s);
    }

    /* 1. Late: last 8 branching states (d >= 1, popcount3(sm) >= 2) */
    int late_ds[8];
    int n_late = 0;
    for (int d = 1; d < hc && n_late < 8; d++) {
        int j = (latest - d + hlen) % hlen;
        const SnakeState *q = &v->hist_buf[(size_t)env_idx * (size_t)hlen + j];
        int sm = 0, fm = 0;
        compute_action_masks(v, q, &sm, &fm);
        if (popcount3(sm) >= 2) {
            late_ds[n_late++] = d;
            EMIT_ROOT(d, 1, sm, q);
        }
    }

    /* 2. Wide bands: {9-16, 17-32, 33-64, 65-128, 129-256}, 2 branching states per band excluding Late */
    static const int BAND_LO[5] = {9, 17, 33, 65, 129};
    static const int BAND_HI[5] = {16, 32, 64, 128, 256};
    for (int bi = 0; bi < 5; bi++) {
        int picked = 0;
        int hi = BAND_HI[bi] < (hc - 1) ? BAND_HI[bi] : (hc - 1);
        for (int d = BAND_LO[bi]; d <= hi && picked < 2; d++) {
            int in_late = 0;
            for (int k = 0; k < n_late; k++) {
                if (late_ds[k] == d) { in_late = 1; break; }
            }
            if (in_late) continue;
            int j = (latest - d + hlen) % hlen;
            const SnakeState *q = &v->hist_buf[(size_t)env_idx * (size_t)hlen + j];
            int sm = 0, fm = 0;
            compute_action_masks(v, q, &sm, &fm);
            if (popcount3(sm) >= 2) {
                EMIT_ROOT(d, 2 + bi, sm, q);
                picked++;
            }
        }
    }
    #undef EMIT_ROOT
    return out_n;
}

void vec_get_repair_stats(const VecSnake *v, uint64_t *stats_out) {
    /* stats_out[0..19]:
     * 0..7: free_cnt, free_push, trap_cnt, trap_push, greedy_fatal, greedy_chk, segs_done, segs_surv
     * 8..12: stall_cnt, stall_push, stall_events, nearmiss_cnt, nearmiss_push
     * 13..16: stall_segs_ate, stall_segs_stalled, stall_segs_collided, stall_segs_cutoff_nofood
     * 17..19: draws_free, draws_trap, draws_stall */
    stats_out[0] = v->free_pool ? (uint64_t)pool_total_count(v->free_pool) : 0ULL;
    stats_out[1] = v->free_pool ? v->free_pool->total_pushed : 0ULL;
    stats_out[2] = v->trap_pool ? (uint64_t)pool_total_count(v->trap_pool) : 0ULL;
    stats_out[3] = v->trap_pool ? v->trap_pool->total_pushed : 0ULL;
    stats_out[4] = v->greedy_fatal_free_count;
    stats_out[5] = v->greedy_checked_count;
    stats_out[6] = v->repair_segs_done;
    stats_out[7] = v->repair_segs_survived;
    stats_out[8] = v->stall_pool ? (uint64_t)pool_total_count(v->stall_pool) : 0ULL;
    stats_out[9] = v->stall_pool ? v->stall_pool->total_pushed : 0ULL;
    stats_out[10] = v->stall_events;
    stats_out[11] = v->nearmiss_pool ? (uint64_t)pool_total_count(v->nearmiss_pool) : 0ULL;
    stats_out[12] = v->nearmiss_pool ? v->nearmiss_pool->total_pushed : 0ULL;
    stats_out[13] = v->stall_segs_ate;
    stats_out[14] = v->stall_segs_stalled;
    stats_out[15] = v->stall_segs_collided;
    stats_out[16] = v->stall_segs_cutoff_nofood;
    stats_out[17] = v->draws_free;
    stats_out[18] = v->draws_trap;
    stats_out[19] = v->draws_stall;
}

static inline int is_stall_snapshot_feasible(const VecSnake *v, const SnakeState *cs) {
    if (cs->food_r < 0 || cs->food_c < 0) return 0;
    int n = v->n;
    int area = v->area;
    int hr = cs->snake_r[cs->head_ptr];
    int hc = cs->snake_c[cs->head_ptr];
    int fr = cs->food_r;
    int fc = cs->food_c;
    int lim = max_no_food(v, cs);
    int rem_actions = (lim + 1) - cs->steps_since_food;
    int mdist = abs(hr - fr) + abs(hc - fc);
    if (mdist > rem_actions) return 0;
    /* True 4-neighbor BFS shortest path to food through currently empty cells */
    uint8_t vis[MAX_CELLS];
    int16_t qr[MAX_CELLS], qc[MAX_CELLS], qd[MAX_CELLS];
    memset(vis, 0, (size_t)area);
    int qh = 0, qt = 0;
    vis[hr * n + hc] = 1;
    qr[qt] = (int16_t)hr;
    qc[qt] = (int16_t)hc;
    qd[qt] = 0;
    qt++;
    while (qh < qt) {
        int r = qr[qh], c = qc[qh], d = qd[qh];
        qh++;
        if (d >= rem_actions) continue;
        for (int dir = 0; dir < 4; dir++) {
            int rr = r + DR[dir];
            int cc = c + DC[dir];
            if (rr < 0 || rr >= n || cc < 0 || cc >= n) continue;
            if (rr == fr && cc == fc) return 1;
            int idx = rr * n + cc;
            if (vis[idx] || cs->occ[idx]) continue;
            vis[idx] = 1;
            qr[qt] = (int16_t)rr;
            qc[qt] = (int16_t)cc;
            qd[qt] = (int16_t)(d + 1);
            qt++;
        }
    }
    return 0;
}

void vec_get_obs_v2(const VecSnake *v, int16_t *boards_v2_out, float *stall_frac_out) {
    int num_envs = v->num_envs;
    int area = v->area;
    #pragma omp parallel for schedule(static) if(num_envs >= 64)
    for (int i = 0; i < num_envs; i++) {
        write_obs_v2_one(v, &v->envs[i], boards_v2_out + (size_t)i * area, stall_frac_out + i);
    }
}

void vec_get_raw_heads(const VecSnake *v, int32_t *raw_head_out) {
    int num_envs = v->num_envs;
    int n = v->n;
    for (int i = 0; i < num_envs; i++) {
        const SnakeState *s = &v->envs[i];
        raw_head_out[i] = (int32_t)(s->snake_r[s->head_ptr] * n + s->snake_c[s->head_ptr]);
    }
}

void vec_step_repair(
    VecSnake *v,
    const int32_t *actions,
    const int32_t *greedy_actions,
    const float *logits_in,
    uint8_t *boards_out,
    int32_t *head_idx_out,
    int16_t *length_out,
    uint8_t *flood_out,
    float *rewards_out,
    uint8_t *dones_out,
    uint8_t *truncs_out,
    uint8_t *reasons_out,
    int32_t *ep_scores_out,
    int32_t *ep_steps_out,
    uint8_t *ep_is_curr_out,
    int16_t *ep_lens_out,
    uint8_t *trunc_boards_out,
    int32_t *trunc_head_out,
    int16_t *trunc_len_out,
    int16_t *trunc_boards_v2_out,
    float *trunc_stall_out
) {
    int num_envs = v->num_envs;
    int num_opening = v->num_opening_lanes;
    int num_normal = num_envs - v->num_repair_lanes - num_opening;
    int opening_end = num_normal + num_opening;
    int area = v->area;
    int hlen = v->hist_len > 0 ? v->hist_len : REPAIR_HIST_LEN;
    static const int TRAP_OFFSETS[5] = {4, 16, 32, 64, 127};
    static const int STALL_OFFSETS[5] = {127, 64, 32, 16, 4};
    static const int CFPI_STALL_OFFSETS[4] = {64, 128, 256, 384};

    /* 1. Normal training lanes: capture pre-action history, greedy-fatal/nearmiss free blunders, trap & stall predecessors */
    for (int i = 0; i < num_normal; i++) {
        SnakeState *s = &v->envs[i];
        int sm = 0, fm = 0;
        if (v->num_repair_lanes > 0) {
            compute_action_masks(v, s, &sm, &fm);
        }

        if (v->num_repair_lanes > 0 && greedy_actions) {
            int ga = greedy_actions[i];
            v->greedy_checked_count++;
            if (ga >= 0 && ga < 3 && !(sm & (1 << ga)) && (fm != 0)) {
                v->greedy_fatal_free_count++;
                if (v->ep_free_pushes[i] < 2) {
                    pool_push(v->free_pool, s, area);
                    if (v->repair_choice_mode) {
                        for (int d = 1, k = 0; d <= v->hist_count[i] && k < 3; ++d) {
                            int j = (v->hist_pos[i] - d + hlen) % hlen;
                            const SnakeState *q = &v->hist_buf[(size_t)i * (size_t)hlen + j];
                            int m = 0, f = 0;
                            compute_action_masks(v, q, &m, &f);
                            if (popcount3(m) < 2) continue;
                            pool_push(v->free_pool, q, area);
                            ++k;
                        }
                    }
                    v->ep_free_pushes[i]++;
                }
            } else if (v->nearmiss_margin > 0.0f && logits_in != NULL &&
                       fm != 0 && sm != 7 && ga >= 0 && ga < 3 && (sm & (1 << ga)) &&
                       v->ep_nearmiss_pushes[i] < 1) {
                const float *lg = logits_in + (size_t)i * 3;
                float max_safe = -1e30f;
                float max_fatal = -1e30f;
                for (int a = 0; a < 3; a++) {
                    if (sm & (1 << a)) {
                        if (lg[a] > max_safe) max_safe = lg[a];
                    } else {
                        if (lg[a] > max_fatal) max_fatal = lg[a];
                    }
                }
                if ((max_safe - max_fatal) <= v->nearmiss_margin) {
                    pool_push(v->nearmiss_pool, s, area);
                    v->ep_nearmiss_pushes[i]++;
                }
            }

            /* CFPI Capture 0: immediate greedy fatal with legal alt, OR safe-vs-fatal margin <= 1.0 */
            if (v->cfpi_enabled && sm != 0 && sm != 7 && ga >= 0 && ga < 3 && v->ep_cfpi_blunder_pushes[i] < 4) {
                int cap_blunder = !(sm & (1 << ga));
                if (!cap_blunder && logits_in != NULL) {
                    const float *lg = logits_in + (size_t)i * 3;
                    float max_safe = -1e30f;
                    float max_fatal = -1e30f;
                    for (int a = 0; a < 3; a++) {
                        if (sm & (1 << a)) {
                            if (lg[a] > max_safe) max_safe = lg[a];
                        } else {
                            if (lg[a] > max_fatal) max_fatal = lg[a];
                        }
                    }
                    if ((max_safe - max_fatal) <= 1.0f) cap_blunder = 1;
                }
                if (cap_blunder) {
                    cfpi_push(v, s, 0, (uint8_t)sm, v->cfpi_next_incident++);
                    v->ep_cfpi_blunder_pushes[i]++;
                }
            }
        }

        /* CFPI Capture 2a: proactive progress-failure branching states at fill>=75%, >=128 no-food, every 64 steps */
        if (v->cfpi_enabled && s->length * 4 >= area * 3 &&
            s->steps_since_food >= 128 && ((s->steps_since_food - 128) % 64 == 0) &&
            popcount3(sm) >= 2) {
            cfpi_push(v, s, 2, (uint8_t)sm, v->cfpi_next_incident++);
        }

        /* Push current pre-step state into per-lane circular history */
        if (v->num_repair_lanes > 0) {
            int hp = v->hist_pos[i];
            v->hist_buf[(size_t)i * (size_t)hlen + hp] = *s;
            v->hist_pos[i] = (hp + 1) % hlen;
            if (v->hist_count[i] < hlen) v->hist_count[i]++;
        }

        step_one(
            v, s, actions[i],
            rewards_out + i, dones_out + i, reasons_out + i,
            ep_scores_out + i, ep_steps_out + i, ep_is_curr_out + i, ep_lens_out + i,
            -1, -1, 0
        );
        truncs_out[i] = 0;

        if (dones_out[i]) {
            uint8_t rs = reasons_out[i];
            if (v->num_repair_lanes > 0 && (rs == REASON_WALL || rs == REASON_SELF) && sm == 0 && v->hist_count[i] > 1) {
                int hc = v->hist_count[i];
                int latest = (v->hist_pos[i] - 1 + hlen) % hlen;
                if (v->repair_choice_mode) {
                    for (int d = 1, k = 0; d <= hc - 1 && k < 4; ++d) {
                        int j = (latest - d + hlen) % hlen;
                        const SnakeState *q = &v->hist_buf[(size_t)i * (size_t)hlen + j];
                        int m = 0, f = 0;
                        compute_action_masks(v, q, &m, &f);
                        if (popcount3(m) < 2) continue;
                        pool_push(v->trap_pool, q, area);
                        ++k;
                    }
                } else {
                    int pushed = 0;
                    int used_idx[5];
                    for (int oi = 0; oi < 5 && pushed < 4; oi++) {
                        int base_off = TRAP_OFFSETS[oi];
                        if (base_off >= hc) continue;
                        int chosen_off = -1;
                        for (int d = 0; d <= 3; d++) {
                            int cand[2] = {base_off + d, base_off - d};
                            for (int ci = 0; ci < (d == 0 ? 1 : 2); ci++) {
                                int off = cand[ci];
                                if (off < 1 || off >= hc) continue;
                                int hidx = (latest - off + hlen) % hlen;
                                const SnakeState *cs = &v->hist_buf[(size_t)i * (size_t)hlen + hidx];
                                int csm = 0, cfm = 0;
                                compute_action_masks(v, cs, &csm, &cfm);
                                if (popcount3(csm) >= 2) {
                                    chosen_off = off;
                                    break;
                                }
                            }
                            if (chosen_off >= 0) break;
                        }
                        if (chosen_off < 0) chosen_off = base_off;
                        int hidx = (latest - chosen_off + hlen) % hlen;
                        int dup = 0;
                        for (int k = 0; k < pushed; k++) {
                            if (used_idx[k] == hidx) { dup = 1; break; }
                        }
                        if (dup) continue;
                        used_idx[pushed++] = hidx;
                        pool_push(v->trap_pool, &v->hist_buf[(size_t)i * (size_t)hlen + hidx], area);
                    }
                }
                /* CFPI Capture 1: last 8 branching decisions within 256 steps before trapped collision */
                if (v->cfpi_enabled) {
                    uint64_t inc = v->cfpi_next_incident++;
                    int max_d = (hc - 1 < 256) ? (hc - 1) : 256;
                    for (int d = 1, k = 0; d <= max_d && k < 8; ++d) {
                        int j = (latest - d + hlen) % hlen;
                        const SnakeState *q = &v->hist_buf[(size_t)i * (size_t)hlen + j];
                        int m = 0, f = 0;
                        compute_action_masks(v, q, &m, &f);
                        if (popcount3(m) < 2) continue;
                        cfpi_push(v, q, 1, (uint8_t)m, inc);
                        ++k;
                    }
                }
            } else if (rs == REASON_STALL) {
                v->stall_events++;
                if (v->num_repair_stall > 0 && v->hist_count[i] > 1) {
                    int hc = v->hist_count[i];
                    int latest = (v->hist_pos[i] - 1 + hlen) % hlen;
                    int pushed = 0;
                    int used_idx[3];
                    for (int oi = 0; oi < 5 && pushed < 2; oi++) {
                        int base_off = STALL_OFFSETS[oi];
                        if (base_off >= hc) continue;
                        int chosen_off = -1;
                        int fallback_off = -1;
                        for (int d = 0; d <= 3; d++) {
                            int cand[2] = {base_off + d, base_off - d};
                            for (int ci = 0; ci < (d == 0 ? 1 : 2); ci++) {
                                int off = cand[ci];
                                if (off < 1 || off >= hc) continue;
                                int hidx = (latest - off + hlen) % hlen;
                                const SnakeState *cs = &v->hist_buf[(size_t)i * (size_t)hlen + hidx];
                                if (!is_stall_snapshot_feasible(v, cs)) continue;
                                if (fallback_off < 0) fallback_off = off;
                                int csm = 0, cfm = 0;
                                compute_action_masks(v, cs, &csm, &cfm);
                                if (popcount3(csm) >= 2) {
                                    chosen_off = off;
                                    break;
                                }
                            }
                            if (chosen_off >= 0) break;
                        }
                        if (chosen_off < 0) chosen_off = fallback_off;
                        if (chosen_off < 0) continue;
                        int hidx = (latest - chosen_off + hlen) % hlen;
                        int dup = 0;
                        for (int k = 0; k < pushed; k++) {
                            if (used_idx[k] == hidx) { dup = 1; break; }
                        }
                        if (dup) continue;
                        used_idx[pushed++] = hidx;
                        pool_push(v->stall_pool, &v->hist_buf[(size_t)i * (size_t)hlen + hidx], area);
                    }
                }
                /* CFPI Capture 2b: branching stall predecessors around {64, 128, 256, 384} within 512-step history */
                if (v->cfpi_enabled && v->hist_count[i] > 1) {
                    int hc = v->hist_count[i];
                    int latest = (v->hist_pos[i] - 1 + hlen) % hlen;
                    uint64_t inc = v->cfpi_next_incident++;
                    int used_idx[4];
                    int pushed = 0;
                    for (int oi = 0; oi < 4; oi++) {
                        int base_off = CFPI_STALL_OFFSETS[oi];
                        if (base_off >= hc) continue;
                        int chosen_off = -1;
                        int chosen_sm = 0;
                        for (int d = 0; d <= 16; d++) {
                            int cand[2] = {base_off + d, base_off - d};
                            for (int ci = 0; ci < (d == 0 ? 1 : 2); ci++) {
                                int off = cand[ci];
                                if (off < 1 || off >= hc) continue;
                                int hidx = (latest - off + hlen) % hlen;
                                const SnakeState *cs = &v->hist_buf[(size_t)i * (size_t)hlen + hidx];
                                int csm = 0, cfm = 0;
                                compute_action_masks(v, cs, &csm, &cfm);
                                if (popcount3(csm) >= 2) {
                                    chosen_off = off;
                                    chosen_sm = csm;
                                    break;
                                }
                            }
                            if (chosen_off >= 0) break;
                        }
                        if (chosen_off < 0) continue;
                        int hidx = (latest - chosen_off + hlen) % hlen;
                        int dup = 0;
                        for (int k = 0; k < pushed; k++) {
                            if (used_idx[k] == hidx) { dup = 1; break; }
                        }
                        if (dup) continue;
                        used_idx[pushed++] = hidx;
                        cfpi_push(v, &v->hist_buf[(size_t)i * (size_t)hlen + hidx], 2, (uint8_t)chosen_sm, inc);
                    }
                }
            }
            if (v->auto_reset) {
                reset_one(v, s);
            }
            if (v->num_repair_lanes > 0) {
                v->hist_pos[i] = 0;
                v->hist_count[i] = 0;
                v->ep_free_pushes[i] = 0;
                v->ep_nearmiss_pushes[i] = 0;
                if (v->ep_cfpi_blunder_pushes) v->ep_cfpi_blunder_pushes[i] = 0;
            }
        }
        write_obs_one(
            v, s,
            boards_out + (size_t)i * area,
            head_idx_out + i,
            length_out + i,
            flood_out ? (flood_out + (size_t)i * area) : NULL
        );
    }

    /* 1b. Dedicated natural opening lanes: length-3 center spawn until target_score, true done, or max_steps */
    for (int i = num_normal; i < opening_end; i++) {
        SnakeState *s = &v->envs[i];
        step_one(
            v, s, actions[i],
            rewards_out + i, dones_out + i, reasons_out + i,
            ep_scores_out + i, ep_steps_out + i, ep_is_curr_out + i, ep_lens_out + i,
            -1, -1, 0
        );
        truncs_out[i] = 0;
        int need_reset = 0;
        if (dones_out[i]) {
            v->opening_segs_done++;
            if (reasons_out[i] == REASON_STALL) v->opening_segs_stalled++;
            else if (reasons_out[i] == REASON_WIN) v->opening_segs_reached++;
            else v->opening_segs_collided++;
            need_reset = 1;
        } else {
            v->opening_steps_left[i]--;
            if (s->score >= v->opening_target_score || v->opening_steps_left[i] <= 0) {
                /* Artificial segment cutoff: export post-step obs for value bootstrap BEFORE resetting */
                truncs_out[i] = 1;
                write_obs_one(
                    v, s,
                    trunc_boards_out + (size_t)i * area,
                    trunc_head_out + i,
                    trunc_len_out + i,
                    NULL
                );
                if (trunc_boards_v2_out && trunc_stall_out) {
                    write_obs_v2_one(v, s, trunc_boards_v2_out + (size_t)i * area, trunc_stall_out + i);
                }
                v->opening_segs_done++;
                if (s->score >= v->opening_target_score) v->opening_segs_reached++;
                need_reset = 1;
            }
        }
        if (need_reset) {
            reset_one_natural(v, s);
            v->opening_steps_left[i] = v->opening_max_steps;
        }
        write_obs_one(
            v, s,
            boards_out + (size_t)i * area,
            head_idx_out + i,
            length_out + i,
            flood_out ? (flood_out + (size_t)i * area) : NULL
        );
    }

    /* 2. Dedicated repair lanes: run on-policy repair segments with exact cutoff bootstrapping */
    for (int i = opening_end; i < num_envs; i++) {
        SnakeState *s = &v->envs[i];
        step_one(
            v, s, actions[i],
            rewards_out + i, dones_out + i, reasons_out + i,
            ep_scores_out + i, ep_steps_out + i, ep_is_curr_out + i, ep_lens_out + i,
            -1, -1, 0
        );
        if (s->score > v->repair_start_score[i]) {
            v->repair_ate[i] = 1;
        }
        truncs_out[i] = 0;
        int need_restore = 0;
        if (dones_out[i]) {
            if (v->repair_active[i]) {
                v->repair_segs_done++;
                if (reasons_out[i] == REASON_WIN) v->repair_segs_survived++;
                if (v->repair_origin[i] == 3) {
                    if (reasons_out[i] == REASON_STALL) v->stall_segs_stalled++;
                    else if (reasons_out[i] == REASON_WIN || v->repair_ate[i]) v->stall_segs_ate++;
                    else v->stall_segs_collided++;
                }
            }
            need_restore = 1;
        } else {
            v->repair_steps_left[i]--;
            if (v->repair_steps_left[i] <= 0) {
                /* Artificial segment cutoff: export post-step obs for value bootstrap BEFORE restoring */
                truncs_out[i] = 1;
                write_obs_one(
                    v, s,
                    trunc_boards_out + (size_t)i * area,
                    trunc_head_out + i,
                    trunc_len_out + i,
                    NULL
                );
                if (trunc_boards_v2_out && trunc_stall_out) {
                    write_obs_v2_one(v, s, trunc_boards_v2_out + (size_t)i * area, trunc_stall_out + i);
                }
                if (v->repair_active[i]) {
                    v->repair_segs_done++;
                    v->repair_segs_survived++;
                    if (v->repair_origin[i] == 3) {
                        if (v->repair_ate[i]) v->stall_segs_ate++;
                        else v->stall_segs_cutoff_nofood++;
                    }
                }
                need_restore = 1;
            }
        }
        if (need_restore) {
            int rel = i - opening_end;
            const StatePool *order[3];
            uint8_t origins[3];
            int n_ord = 0;
            int n_true_free = v->num_repair_free - v->num_repair_nearmiss;
            if (rel < n_true_free) {
                order[n_ord] = v->free_pool;  origins[n_ord++] = 1;
                order[n_ord] = v->trap_pool;  origins[n_ord++] = 2;
                if (v->num_repair_stall > 0) { order[n_ord] = v->stall_pool; origins[n_ord++] = 3; }
            } else if (rel < v->num_repair_free) {
                order[n_ord] = v->nearmiss_pool; origins[n_ord++] = 4;
                order[n_ord] = v->free_pool;     origins[n_ord++] = 1;
                order[n_ord] = v->trap_pool;     origins[n_ord++] = 2;
            } else if (rel < v->num_repair_free + v->num_repair_trap) {
                order[n_ord] = v->trap_pool;  origins[n_ord++] = 2;
                order[n_ord] = v->free_pool;  origins[n_ord++] = 1;
                if (v->num_repair_stall > 0) { order[n_ord] = v->stall_pool; origins[n_ord++] = 3; }
            } else {
                order[n_ord] = v->stall_pool; origins[n_ord++] = 3;
                order[n_ord] = v->trap_pool;  origins[n_ord++] = 2;
                order[n_ord] = v->free_pool;  origins[n_ord++] = 1;
            }
            Rng lane_rng = s->rng;
            SnakeState snap;
            int got = 0;
            uint8_t got_origin = 0;
            int got_band = -1;
            for (int k = 0; k < n_ord; k++) {
                float lw = (origins[k] == 2) ? v->repair_late_weight : 0.0f;
                if (pool_sample_ex(order[k], &lane_rng, v->repair_min_pool_size, lw, &snap, &got_band)) {
                    got = 1;
                    got_origin = origins[k];
                    break;
                }
            }
            if (got) {
                *s = snap;
                s->rng = lane_rng;
                v->repair_active[i] = 1;
                v->repair_origin[i] = got_origin;
                if (got_origin == 1 || got_origin == 4) v->draws_free++;
                else if (got_origin == 2) {
                    v->draws_trap++;
                    if (got_band >= 0 && got_band < REPAIR_FILL_BANDS) v->trap_band_draws[got_band]++;
                }
                else if (got_origin == 3) v->draws_stall++;
            } else {
                s->rng = lane_rng;
                reset_one(v, s);
                v->repair_active[i] = 0;
                v->repair_origin[i] = 0;
            }
            v->repair_ate[i] = 0;
            v->repair_start_score[i] = s->score;
            v->repair_steps_left[i] = v->repair_max_steps;
        }
        write_obs_one(
            v, s,
            boards_out + (size_t)i * area,
            head_idx_out + i,
            length_out + i,
            flood_out ? (flood_out + (size_t)i * area) : NULL
        );
    }
}
