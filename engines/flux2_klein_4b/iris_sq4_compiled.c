/*
 * iris_sq4.c - Sequential-pread `.sq4` binary reader (no Darwin mmap cliff)
 */
#include "iris_sq4.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int pread_all(int fd, void *buf, size_t n, off_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, p + done, n - done, off + (off_t)done);
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

iris_sq4_file_t *iris_sq4_open(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 8) {
        close(fd);
        return NULL;
    }

    uint8_t hdr[8];
    int is_sq8 = 0, is_nf4 = 0, is_mixed = 0;
    if (pread_all(fd, hdr, 8, 0) != 0) { close(fd); return NULL; }
    if (memcmp(hdr, "SQ8\x01", 4) == 0) is_sq8 = 1;
    else if (memcmp(hdr, "NF4\x01", 4) == 0) is_nf4 = 1;
    else if (memcmp(hdr, "MX48", 4) == 0) is_mixed = 1;
    else if (memcmp(hdr, IRIS_SQ4_MAGIC, 4) != 0) {
        close(fd);
        return NULL;
    }

    uint32_t num_layers = 0;
    memcpy(&num_layers, hdr + 4, 4);

    iris_sq4_file_t *sf = (iris_sq4_file_t *)calloc(1, sizeof(*sf));
    if (!sf) { close(fd); return NULL; }
    sf->fd = fd;
    sf->file_size = (size_t)st.st_size;
    sf->num_layers = num_layers;
    sf->layers = (iris_sq4_layer_t *)calloc(num_layers, sizeof(iris_sq4_layer_t));
    if (!sf->layers) { free(sf); close(fd); return NULL; }

    uint64_t pos = 8;
    for (uint32_t i = 0; i < num_layers; i++) {
        uint32_t name_len = 0;
        if (pread_all(fd, &name_len, 4, (off_t)pos) != 0 || name_len > 4096) goto fail;
        pos += 4;

        char *name = (char *)malloc(name_len + 1);
        if (!name || pread_all(fd, name, name_len, (off_t)pos) != 0) {
            free(name);
            goto fail;
        }
        name[name_len] = '\0';
        pos += name_len;

        uint32_t meta[5];
        if (pread_all(fd, meta, 20, (off_t)pos) != 0) {
            free(name);
            goto fail;
        }
        pos += 20;

        iris_sq4_layer_t *l = &sf->layers[i];
        l->name = name;
        l->out_f = meta[0];
        l->in_f = meta[1];
        l->rank = meta[2];
        l->group_size = meta[3];
        int layer_is_sq8 = is_mixed ? ((meta[4] & 4u) != 0) : is_sq8;
        int layer_is_nf4 = is_mixed ? ((meta[4] & 2u) != 0) : is_nf4;
        l->has_bias = (meta[4] & 1u) | (layer_is_nf4 ? 2u : 0u);

        l->bytes_qweight = layer_is_sq8 ? ((size_t)l->out_f * l->in_f) : ((size_t)l->out_f * (l->in_f / 2));
        l->bytes_scales = (size_t)l->out_f * (l->in_f / l->group_size) * 2;
        l->bytes_inv_smooth = (size_t)l->in_f * 2;
        l->bytes_l1 = (size_t)l->out_f * l->rank * 2;
        l->bytes_l2 = (size_t)l->rank * l->in_f * 2;
        l->bytes_bias = (meta[4] & 1u) ? (size_t)l->out_f * 2 : 0;

        l->off_qweight = pos;    pos += l->bytes_qweight;
        l->off_scales = pos;     pos += l->bytes_scales;
        l->off_inv_smooth = pos; pos += l->bytes_inv_smooth;
        l->off_l1 = pos;         pos += l->bytes_l1;
        l->off_l2 = pos;         pos += l->bytes_l2;
        l->off_bias = pos;       pos += l->bytes_bias;
    }
    return sf;

fail:
    iris_sq4_close(sf);
    return NULL;
}

void iris_sq4_close(iris_sq4_file_t *sf) {
    if (!sf) return;
    if (sf->layers) {
        for (uint32_t i = 0; i < sf->num_layers; i++) free(sf->layers[i].name);
        free(sf->layers);
    }
    if (sf->fd >= 0) close(sf->fd);
    free(sf);
}

const iris_sq4_layer_t *iris_sq4_find(const iris_sq4_file_t *sf, const char *name) {
    if (!sf || !name) return NULL;
    for (uint32_t i = 0; i < sf->num_layers; i++) {
        if (strcmp(sf->layers[i].name, name) == 0) return &sf->layers[i];
    }
    return NULL;
}

int iris_sq4_read_layer(const iris_sq4_file_t *sf, const iris_sq4_layer_t *l,
                        void *qweight_dst, void *scales_dst, void *inv_smooth_dst,
                        void *l1_dst, void *l2_dst) {
    if (!sf || !l) return -1;
    if (qweight_dst && pread_all(sf->fd, qweight_dst, l->bytes_qweight, (off_t)l->off_qweight) != 0)
        return -1;
    if (scales_dst && pread_all(sf->fd, scales_dst, l->bytes_scales, (off_t)l->off_scales) != 0)
        return -1;
    if (inv_smooth_dst && pread_all(sf->fd, inv_smooth_dst, l->bytes_inv_smooth, (off_t)l->off_inv_smooth) != 0)
        return -1;
    if (l1_dst && l->bytes_l1 > 0 && pread_all(sf->fd, l1_dst, l->bytes_l1, (off_t)l->off_l1) != 0)
        return -1;
    if (l2_dst && l->bytes_l2 > 0 && pread_all(sf->fd, l2_dst, l->bytes_l2, (off_t)l->off_l2) != 0)
        return -1;
    return 0;
}

/* Stack `count` layers row-wise (e.g., [Q; K; V] or [Gate; Up]):
 *   qweight_cat = vertical concat [sum(out_i), in_f/2]
 *   scales_cat  = vertical concat [sum(out_i), in_f/group_size]
 *   L1_blockdiag = [sum(out_i), sum(rank_i)] (block-diagonal in fp16)
 *   L2_cat       = [sum(rank_i), in_f]       (vertical concat)
 */
int iris_sq4_read_stacked(const iris_sq4_file_t *sf, const iris_sq4_layer_t **ls, int count,
                          void *qweight_dst, void *scales_dst, void *l1_dst, void *l2_dst,
                          uint32_t *out_total_rows, uint32_t *out_total_rank) {
    if (!sf || !ls || count <= 0) return -1;
    uint32_t total_rows = 0, total_rank = 0;
    uint32_t in_f = ls[0]->in_f;
    for (int i = 0; i < count; i++) {
        if (!ls[i] || ls[i]->in_f != in_f) return -1;
        total_rows += ls[i]->out_f;
        total_rank += ls[i]->rank;
    }
    if (out_total_rows) *out_total_rows = total_rows;
    if (out_total_rank) *out_total_rank = total_rank;

    if (l1_dst && total_rank > 0) {
        memset(l1_dst, 0, (size_t)total_rows * total_rank * 2);
    }

    uint8_t *qw_p = (uint8_t *)qweight_dst;
    uint8_t *sc_p = (uint8_t *)scales_dst;
    uint16_t *l1_base = (uint16_t *)l1_dst;
    uint8_t *l2_p = (uint8_t *)l2_dst;

    uint32_t row_off = 0, rank_off = 0;
    for (int i = 0; i < count; i++) {
        const iris_sq4_layer_t *l = ls[i];
        if (qw_p) {
            if (pread_all(sf->fd, qw_p, l->bytes_qweight, (off_t)l->off_qweight) != 0) return -1;
            qw_p += l->bytes_qweight;
        }
        if (sc_p) {
            if (pread_all(sf->fd, sc_p, l->bytes_scales, (off_t)l->off_scales) != 0) return -1;
            sc_p += l->bytes_scales;
        }
        if (l1_base && l->rank > 0) {
            uint16_t *tmp = (uint16_t *)malloc(l->bytes_l1);
            if (!tmp || pread_all(sf->fd, tmp, l->bytes_l1, (off_t)l->off_l1) != 0) {
                free(tmp);
                return -1;
            }
            for (uint32_t r = 0; r < l->out_f; r++) {
                memcpy(l1_base + (size_t)(row_off + r) * total_rank + rank_off,
                       tmp + (size_t)r * l->rank,
                       (size_t)l->rank * 2);
            }
            free(tmp);
        }
        if (l2_p && l->rank > 0) {
            if (pread_all(sf->fd, l2_p, l->bytes_l2, (off_t)l->off_l2) != 0) return -1;
            l2_p += l->bytes_l2;
        }
        row_off += l->out_f;
        rank_off += l->rank;
    }
    return 0;
}
