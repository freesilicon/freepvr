// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FreePVR Contributors
/*
 * Shared confined file-I/O, JSON escaping, and bounded allocation helpers
 * for FreePVR Vulkan black-box probe binaries.
 */
#ifndef FREEPVR_VK_PROBE_COMMON_H
#define FREEPVR_VK_PROBE_COMMON_H

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static inline bool freepvr_component_is_confined(const char *name) {
    if (name == NULL || name[0] == '\0' || strcmp(name, ".") == 0 || strcmp(name, "..") == 0) {
        return false;
    }
    for (const unsigned char *p = (const unsigned char *)name; *p != '\0'; ++p) {
        if (*p == '/' || *p < 0x20 || *p == 0x7f) {
            return false;
        }
    }
    return true;
}

static inline bool freepvr_format_confined_component(char *dst, size_t dst_len, const char *fmt, ...) {
    if (dst == NULL || dst_len == 0 || fmt == NULL) {
        return false;
    }
    va_list ap;
    va_start(ap, fmt);
    int written = vsnprintf(dst, dst_len, fmt, ap);
    va_end(ap);
    if (written < 0 || (size_t)written >= dst_len || !freepvr_component_is_confined(dst)) {
        dst[0] = '\0';
        return false;
    }
    return true;
}

static inline void freepvr_close_fd(int fd) {
    if (fd >= 0) {
        close(fd);
    }
}

static inline void *freepvr_calloc_bounded(size_t count, size_t elem, size_t max_count) {
    if (count == 0 || elem == 0 || count > max_count || count > SIZE_MAX / elem) {
        return NULL;
    }
    return calloc(count, elem);
}

static inline bool freepvr_write_confined_at(int dirfd, const char *name, const void *data, size_t size) {
    if (dirfd < 0 || !freepvr_component_is_confined(name)) {
        return false;
    }
    int fd = openat(dirfd, name, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0) {
        return false;
    }
    const uint8_t *bytes = (const uint8_t *)data;
    size_t off = 0;
    while (off < size) {
        ssize_t n = write(fd, bytes + off, size - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(fd);
            return false;
        }
        if (n == 0) {
            close(fd);
            return false;
        }
        off += (size_t)n;
    }
    return close(fd) == 0;
}

static inline uint8_t *freepvr_read_confined_at(int dirfd, const char *name, size_t *out_size) {
    if (dirfd < 0 || !freepvr_component_is_confined(name) || out_size == NULL) {
        return NULL;
    }
    int fd = openat(dirfd, name, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 || (st.st_size % 4) != 0) {
        close(fd);
        return NULL;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (buf == NULL) {
        close(fd);
        return NULL;
    }
    size_t off = 0;
    while (off < sz) {
        ssize_t n = read(fd, buf + off, sz - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            free(buf);
            close(fd);
            return NULL;
        }
        if (n == 0) {
            free(buf);
            close(fd);
            return NULL;
        }
        off += (size_t)n;
    }
    close(fd);
    *out_size = sz;
    return buf;
}

static inline void freepvr_json_escape_fputs(FILE *fp, const char *s) {
    fputc('"', fp);
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        if (*p == '"' || *p == '\\') {
            fputc('\\', fp);
            fputc((int)*p, fp);
        } else if (*p == '\n') {
            fputs("\\n", fp);
        } else if (*p == '\r') {
            fputs("\\r", fp);
        } else if (*p == '\t') {
            fputs("\\t", fp);
        } else if (*p < 0x20) {
            fprintf(fp, "\\u%04x", (unsigned)*p);
        } else {
            fputc((int)*p, fp);
        }
    }
    fputc('"', fp);
}

static inline void freepvr_bytes_to_hex(const uint8_t *src, size_t n, char *dst) {
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i) {
        dst[i * 2] = hex[(src[i] >> 4) & 0xF];
        dst[i * 2 + 1] = hex[src[i] & 0xF];
    }
    dst[n * 2] = '\0';
}

#endif /* FREEPVR_VK_PROBE_COMMON_H */
