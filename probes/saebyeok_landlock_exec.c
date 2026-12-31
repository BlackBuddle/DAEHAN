/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) */
/*
 * SAEBYEOK — Minimal C11 Linux Kernel Landlock v1..v4+ Execve & TCP Air-Gap Helper
 *
 * Enforces genuine Linux kernel Landlock LSM (`PR_SET_NO_NEW_PRIVS` +
 * `landlock_create_ruleset` + `landlock_add_rule` + `landlock_restrict_self` + `execv`)
 * for isolated subprocess confinement without requiring `unsafe` inside `saebyeok-gate`.
 *
 * Access Policy (default-deny outside explicit allowlist):
 *   - Filesystem Read-Write: ONLY the isolated `0700` `--cwd` and `--home` directories
 *     (device creation bits `MAKE_CHAR` / `MAKE_BLOCK` stripped; `O_NOFOLLOW` enforced).
 *   - Filesystem Read-Only + Exec: standard system runtime directories (`/usr`, `/bin`,
 *     `/sbin`, `/lib*`, `/etc/ssl`, `/etc/ca-certificates`, `/etc/ld.so.conf.d`, `/proc/self`),
 *     essential runtime files (`/etc/ld.so.cache`, `/etc/localtime`, `/dev/null`,
 *     `/dev/urandom`), the canonical target binary, and optional validated `--ro` paths.
 *   - Strictly Denied Credentials/Configs: `/.config/saebyeok`, `tokens.json`, `tokens.toml`,
 *     `models.toml`, `health_hmac.key`, `gate_hmac.key`, `/.ssh`, `/.aws`, `/.gnupg`, `/.env*`.
 *   - Network Air-Gap (Kernel Landlock ABI >= 4): automatically sets
 *     `handled_access_net = LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP`
 *     with `0` port allow-rules, blocking ALL IPv4/IPv6 TCP `bind()` and `connect()` syscalls
 *     (including loopback `127.0.0.1` gateway reverse access) with kernel `EACCES`.
 *
 * Build:
 *   gcc -std=c11 -O2 -Wall -Wextra -Werror \
 *       probes/saebyeok_landlock_exec.c -o target/release/saebyeok_landlock_exec
 *
 * Usage:
 *   saebyeok_landlock_exec --check-abi
 *   saebyeok_landlock_exec --cwd <DIR> --home <DIR> [--ro <PATH>]... -- <BIN> [ARGS...]
 */

#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

#ifndef __NR_landlock_create_ruleset
#define __NR_landlock_create_ruleset 444
#endif
#ifndef __NR_landlock_add_rule
#define __NR_landlock_add_rule 445
#endif
#ifndef __NR_landlock_restrict_self
#define __NR_landlock_restrict_self 446
#endif

#define SAEBYEOK_LANDLOCK_CREATE_RULESET_VERSION (1U << 0)
#define SAEBYEOK_LANDLOCK_RULE_PATH_BENEATH      1U

/* ABI v1..v5+ filesystem access bitmasks (ABI v5 adds LANDLOCK_ACCESS_FS_IOCTL_DEV = 1ULL << 15) */
#define SAEBYEOK_LL_FS_ABI_V1    ((1ULL << 13) - 1ULL)
#define SAEBYEOK_LL_FS_ABI_V2    ((1ULL << 14) - 1ULL)
#define SAEBYEOK_LL_FS_ABI_V3_V4 ((1ULL << 15) - 1ULL)
#define SAEBYEOK_LL_FS_ABI_V5    ((1ULL << 16) - 1ULL)

#define SAEBYEOK_LL_EXECUTE      (1ULL << 0)
#define SAEBYEOK_LL_WRITE_FILE   (1ULL << 1)
#define SAEBYEOK_LL_READ_FILE    (1ULL << 2)
#define SAEBYEOK_LL_READ_DIR     (1ULL << 3)
#define SAEBYEOK_LL_MAKE_CHAR    (1ULL << 6)
#define SAEBYEOK_LL_MAKE_BLOCK   (1ULL << 11)

/* ABI v4+ TCP network access bitmasks (0 rules added => complete TCP air-gap) */
#define SAEBYEOK_LL_NET_BIND_TCP    (1ULL << 0)
#define SAEBYEOK_LL_NET_CONNECT_TCP (1ULL << 1)
#define SAEBYEOK_LL_NET_ABI_V4      (SAEBYEOK_LL_NET_BIND_TCP | SAEBYEOK_LL_NET_CONNECT_TCP)

#define SAEBYEOK_LL_RO_DIR       (SAEBYEOK_LL_EXECUTE | SAEBYEOK_LL_READ_FILE | SAEBYEOK_LL_READ_DIR)
#define SAEBYEOK_LL_RO_EXEC_FILE (SAEBYEOK_LL_EXECUTE | SAEBYEOK_LL_READ_FILE)
#define SAEBYEOK_LL_RO_DATA_FILE (SAEBYEOK_LL_READ_FILE)
#define SAEBYEOK_LL_RW_DEV_FILE  (SAEBYEOK_LL_READ_FILE | SAEBYEOK_LL_WRITE_FILE)

#define SAEBYEOK_MAX_RO_PATHS    16
#define SAEBYEOK_LANDLOCK_EXIT   126

struct saebyeok_landlock_ruleset_attr_v1 {
    uint64_t handled_access_fs;
};

struct saebyeok_landlock_ruleset_attr_v4 {
    uint64_t handled_access_fs;
    uint64_t handled_access_net;
};

struct saebyeok_landlock_path_beneath_attr {
    uint64_t allowed_access;
    int32_t parent_fd;
} __attribute__((packed));

static void fail_setup(const char *msg, int err_num) {
    if (err_num != 0) {
        fprintf(stderr, "SAEBYEOK_LANDLOCK_SETUP_FAILED: %s (errno=%d: %s)\n",
                msg, err_num, strerror(err_num));
    } else {
        fprintf(stderr, "SAEBYEOK_LANDLOCK_SETUP_FAILED: %s\n", msg);
    }
    _exit(SAEBYEOK_LANDLOCK_EXIT);
}

static bool ascii_contains_ci(const char *haystack, const char *needle) {
    size_t hlen = strlen(haystack);
    size_t nlen = strlen(needle);
    if (nlen == 0 || hlen < nlen) {
        return false;
    }
    for (size_t i = 0; i + nlen <= hlen; ++i) {
        size_t j = 0;
        for (; j < nlen; ++j) {
            unsigned char a = (unsigned char)haystack[i + j];
            unsigned char b = (unsigned char)needle[j];
            if (tolower(a) != tolower(b)) {
                break;
            }
        }
        if (j == nlen) {
            return true;
        }
    }
    return false;
}

static bool path_is_denied(const char *path) {
    if (path == NULL || path[0] == '\0') {
        return true;
    }
    if (strstr(path, "..") != NULL) {
        return true;
    }
    static const char *const denied_tokens[] = {
        "/.ssh",
        "/.config/saebyeok",
        "tokens.json",
        "tokens.toml",
        "models.toml",
        "health_hmac.key",
        "gate_hmac.key",
        "/.aws",
        "/.gnupg",
        "/.env",
    };
    for (size_t i = 0; i < sizeof(denied_tokens) / sizeof(denied_tokens[0]); ++i) {
        if (ascii_contains_ci(path, denied_tokens[i])) {
            return true;
        }
    }
    return false;
}

static uint64_t query_landlock_fs_mask(long *out_abi) {
    errno = 0;
    long abi = syscall(
        __NR_landlock_create_ruleset,
        NULL,
        0,
        SAEBYEOK_LANDLOCK_CREATE_RULESET_VERSION
    );
    if (abi < 1) {
        return 0;
    }
    if (out_abi != NULL) {
        *out_abi = abi;
    }
    if (abi >= 5) {
        return SAEBYEOK_LL_FS_ABI_V5;
    }
    if (abi >= 3) {
        return SAEBYEOK_LL_FS_ABI_V3_V4;
    }
    if (abi == 2) {
        return SAEBYEOK_LL_FS_ABI_V2;
    }
    return SAEBYEOK_LL_FS_ABI_V1;
}

static int create_landlock_ruleset(long abi, uint64_t fs_mask) {
    if (abi >= 4) {
        struct saebyeok_landlock_ruleset_attr_v4 attr4;
        memset(&attr4, 0, sizeof(attr4));
        attr4.handled_access_fs = fs_mask;
        attr4.handled_access_net = SAEBYEOK_LL_NET_ABI_V4;
        return (int)syscall(__NR_landlock_create_ruleset, &attr4, sizeof(attr4), 0);
    }
    struct saebyeok_landlock_ruleset_attr_v1 attr1;
    memset(&attr1, 0, sizeof(attr1));
    attr1.handled_access_fs = fs_mask;
    return (int)syscall(__NR_landlock_create_ruleset, &attr1, sizeof(attr1), 0);
}

static int add_path_rule(
    int ruleset_fd,
    const char *path,
    uint64_t dir_access,
    uint64_t file_access,
    uint64_t fs_mask,
    bool required,
    bool nofollow
) {
    int open_flags = O_PATH | O_CLOEXEC;
    if (nofollow) {
        open_flags |= O_NOFOLLOW;
    }
    errno = 0;
    int fd = open(path, open_flags);
    if (fd < 0) {
        int e = errno;
        if (!required && (e == ENOENT || e == ENOTDIR || e == EACCES || e == ELOOP)) {
            return 0;
        }
        return -1;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        int saved = errno;
        close(fd);
        errno = saved;
        return -1;
    }

    uint64_t access = S_ISDIR(st.st_mode) ? (dir_access & fs_mask) : (file_access & fs_mask);
    if (access == 0) {
        close(fd);
        if (required) {
            errno = EINVAL;
            return -1;
        }
        return 0;
    }

    struct saebyeok_landlock_path_beneath_attr rule;
    memset(&rule, 0, sizeof(rule));
    rule.allowed_access = access;
    rule.parent_fd = fd;

    int rc = (int)syscall(
        __NR_landlock_add_rule,
        ruleset_fd,
        SAEBYEOK_LANDLOCK_RULE_PATH_BENEATH,
        &rule,
        0
    );
    int saved = errno;
    close(fd);
    errno = saved;
    return rc;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--check-abi") == 0) {
        long abi = 0;
        uint64_t mask = query_landlock_fs_mask(&abi);
        if (mask == 0 || abi < 1) {
            fail_setup("kernel Landlock LSM unavailable", errno);
        }
        printf("SAEBYEOK_LANDLOCK_ABI=%ld NET_TCP_AIRGAP=%d\n", abi, abi >= 4 ? 1 : 0);
        return 0;
    }

    const char *cwd_path = NULL;
    const char *home_path = NULL;
    const char *ro_paths[SAEBYEOK_MAX_RO_PATHS];
    size_t ro_count = 0;
    int target_idx = -1;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--") == 0) {
            target_idx = i + 1;
            break;
        }
        if (strcmp(argv[i], "--cwd") == 0 && i + 1 < argc) {
            cwd_path = argv[++i];
        } else if (strcmp(argv[i], "--home") == 0 && i + 1 < argc) {
            home_path = argv[++i];
        } else if (strcmp(argv[i], "--ro") == 0 && i + 1 < argc) {
            if (ro_count >= SAEBYEOK_MAX_RO_PATHS) {
                fail_setup("too many --ro paths", 0);
            }
            ro_paths[ro_count++] = argv[++i];
        } else {
            fail_setup("invalid argument syntax", 0);
        }
    }

    if (cwd_path == NULL || home_path == NULL || target_idx < 0 || target_idx >= argc) {
        fail_setup("missing --cwd, --home, or target binary after --", 0);
    }

    const char *target_bin = argv[target_idx];
    if (cwd_path[0] != '/' || home_path[0] != '/' || target_bin[0] != '/') {
        fail_setup("cwd, home, and target binary must be absolute paths", 0);
    }
    if (path_is_denied(cwd_path) || path_is_denied(home_path) || path_is_denied(target_bin)) {
        fail_setup("path overlaps Landlock-denied credential or configuration path", 0);
    }
    for (size_t i = 0; i < ro_count; ++i) {
        if (ro_paths[i][0] != '/' || path_is_denied(ro_paths[i])) {
            fail_setup("--ro path must be absolute and non-denied", 0);
        }
    }
    for (int i = target_idx + 1; i < argc; ++i) {
        if (path_is_denied(argv[i])) {
            fail_setup("target argv references Landlock-denied credential or config path", 0);
        }
    }

    long abi = 0;
    uint64_t fs_mask = query_landlock_fs_mask(&abi);
    if (fs_mask == 0 || abi < 1) {
        fail_setup("kernel Landlock LSM unavailable", errno);
    }

    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
        fail_setup("prctl(PR_SET_NO_NEW_PRIVS) failed", errno);
    }

    int ruleset_fd = create_landlock_ruleset(abi, fs_mask);
    if (ruleset_fd < 0) {
        fail_setup("landlock_create_ruleset failed", errno);
    }

    uint64_t rw_dir_access = fs_mask & ~(SAEBYEOK_LL_MAKE_CHAR | SAEBYEOK_LL_MAKE_BLOCK);

    /* 1. Required RW isolated sandbox dirs (O_NOFOLLOW: symlinks rejected) */
    if (add_path_rule(ruleset_fd, cwd_path, rw_dir_access, 0, fs_mask, true, true) != 0) {
        int saved = errno;
        close(ruleset_fd);
        fail_setup("landlock_add_rule(--cwd) failed", saved);
    }
    if (add_path_rule(ruleset_fd, home_path, rw_dir_access, 0, fs_mask, true, true) != 0) {
        int saved = errno;
        close(ruleset_fd);
        fail_setup("landlock_add_rule(--home) failed", saved);
    }

    /* 2. Required target binary (read + execute only) */
    if (add_path_rule(
            ruleset_fd,
            target_bin,
            SAEBYEOK_LL_RO_DIR,
            SAEBYEOK_LL_RO_EXEC_FILE,
            fs_mask,
            true,
            false
        ) != 0) {
        int saved = errno;
        close(ruleset_fd);
        fail_setup("landlock_add_rule(target_bin) failed", saved);
    }

    /* 3. Optional caller-provided read-only runtime dirs */
    for (size_t i = 0; i < ro_count; ++i) {
        if (add_path_rule(
                ruleset_fd,
                ro_paths[i],
                SAEBYEOK_LL_RO_DIR,
                SAEBYEOK_LL_RO_EXEC_FILE,
                fs_mask,
                true,
                false
            ) != 0) {
            int saved = errno;
            close(ruleset_fd);
            fail_setup("landlock_add_rule(--ro) failed", saved);
        }
    }

    /* 4. Standard system runtime dirs (read-only + execute) */
    static const char *const ro_exec_dirs[] = {
        "/usr",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
        "/lib32",
        "/etc/ssl",
        "/etc/ca-certificates",
        "/etc/ld.so.conf.d",
        "/etc/alternatives",
        "/proc/self",
    };
    for (size_t i = 0; i < sizeof(ro_exec_dirs) / sizeof(ro_exec_dirs[0]); ++i) {
        if (add_path_rule(
                ruleset_fd,
                ro_exec_dirs[i],
                SAEBYEOK_LL_RO_DIR,
                SAEBYEOK_LL_RO_EXEC_FILE,
                fs_mask,
                false,
                false
            ) != 0) {
            int saved = errno;
            close(ruleset_fd);
            fail_setup("landlock_add_rule(system_ro_dir) failed", saved);
        }
    }

    /* 5. Essential system read-only runtime config & CSPRNG device files */
    static const char *const ro_data_files[] = {
        "/etc/ld.so.cache",
        "/etc/ld.so.conf",
        "/etc/localtime",
        "/dev/zero",
        "/dev/urandom",
        "/dev/random",
    };
    for (size_t i = 0; i < sizeof(ro_data_files) / sizeof(ro_data_files[0]); ++i) {
        if (add_path_rule(
                ruleset_fd,
                ro_data_files[i],
                SAEBYEOK_LL_RO_DIR,
                SAEBYEOK_LL_RO_DATA_FILE,
                fs_mask,
                false,
                false
            ) != 0) {
            int saved = errno;
            close(ruleset_fd);
            fail_setup("landlock_add_rule(system_ro_file) failed", saved);
        }
    }

    /* 6. /dev/null read+write for standard CLI stream redirections */
    if (add_path_rule(
            ruleset_fd,
            "/dev/null",
            0,
            SAEBYEOK_LL_RW_DEV_FILE,
            fs_mask,
            false,
            false
        ) != 0) {
        int saved = errno;
        close(ruleset_fd);
        fail_setup("landlock_add_rule(/dev/null) failed", saved);
    }

    /* 0 LANDLOCK_RULE_NET_PORT rules added: when ABI >= 4, TCP bind/connect is 100% air-gapped! */
    if (syscall(__NR_landlock_restrict_self, ruleset_fd, 0) != 0) {
        int saved = errno;
        close(ruleset_fd);
        fail_setup("landlock_restrict_self failed", saved);
    }
    close(ruleset_fd);

    if (chdir(cwd_path) != 0) {
        fail_setup("chdir(--cwd) failed", errno);
    }

    execv(target_bin, &argv[target_idx]);
    fail_setup("execv(target_bin) failed", errno);
    return SAEBYEOK_LANDLOCK_EXIT;
}
