/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) */
/*
 * DAEHAN — Minimal C11 Linux Kernel Landlock Execve Confinement Helper
 *
 * Used by `daehan-gated` (`#![forbid(unsafe_code)]`) to enforce genuine kernel Landlock
 * (`PR_SET_NO_NEW_PRIVS` + `landlock_create_ruleset` + `landlock_add_rule` +
 * `landlock_restrict_self` + `execv`) on manual-`@cli` subscription subprocesses.
 *
 * Access Policy (default-deny outside explicit allowlist):
 *   - Read-Write: ONLY the isolated 0700 `--cwd` and `--home` directories (no device nodes).
 *   - Read-Only + Exec: standard system runtime directories (`/usr`, `/bin`, `/sbin`, `/lib*`,
 *     `/etc/ssl`, `/etc/ca-certificates`, `/etc/ld.so.conf.d`, `/proc/self`), essential runtime
 *     config/device files (`/etc/ld.so.cache`, `/etc/resolv.conf`, `/etc/hosts`, `/dev/null`,
 *     `/dev/urandom`), the canonical target binary, and optional validated `--ro` dirs.
 *   - Strictly Denied: host `HOME`, `~/.ssh`, `~/.config/daehan`, `gate_hmac.key`, `~/.aws`,
 *     `~/.gnupg`, workspace `.env*`, and all other host paths (kernel returns EACCES).
 *
 * Build:
 *   gcc -std=c11 -O2 -Wall -Wextra -Werror -o target/release/daehan_landlock_exec \
 *       probes/daehan_landlock_exec.c
 *
 * Usage:
 *   daehan_landlock_exec --check-abi
 *   daehan_landlock_exec --cwd <DIR> --home <DIR> [--ro <PATH>]... -- <BIN> [ARGS...]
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

/* Fallback Linux syscall numbers (identical on x86_64 and aarch64 asm-generic) */
#ifndef __NR_landlock_create_ruleset
#define __NR_landlock_create_ruleset 444
#endif
#ifndef __NR_landlock_add_rule
#define __NR_landlock_add_rule 445
#endif
#ifndef __NR_landlock_restrict_self
#define __NR_landlock_restrict_self 446
#endif

#define DAEHAN_LANDLOCK_CREATE_RULESET_VERSION (1U << 0)
#define DAEHAN_LANDLOCK_RULE_PATH_BENEATH      1U

/* ABI v1..v4 filesystem access bitmasks (clamped strictly <= ABI v4 max bit 1ULL << 14) */
#define DAEHAN_LL_FS_ABI_V1    ((1ULL << 13) - 1ULL)
#define DAEHAN_LL_FS_ABI_V2    ((1ULL << 14) - 1ULL)
#define DAEHAN_LL_FS_ABI_V3_V4 ((1ULL << 15) - 1ULL)

#define DAEHAN_LL_EXECUTE      (1ULL << 0)
#define DAEHAN_LL_WRITE_FILE   (1ULL << 1)
#define DAEHAN_LL_READ_FILE    (1ULL << 2)
#define DAEHAN_LL_READ_DIR     (1ULL << 3)
#define DAEHAN_LL_MAKE_CHAR    (1ULL << 6)
#define DAEHAN_LL_MAKE_BLOCK   (1ULL << 11)

#define DAEHAN_LL_RO_DIR       (DAEHAN_LL_EXECUTE | DAEHAN_LL_READ_FILE | DAEHAN_LL_READ_DIR)
#define DAEHAN_LL_RO_EXEC_FILE (DAEHAN_LL_EXECUTE | DAEHAN_LL_READ_FILE)
#define DAEHAN_LL_RO_DATA_FILE (DAEHAN_LL_READ_FILE)
#define DAEHAN_LL_RW_DEV_FILE  (DAEHAN_LL_READ_FILE | DAEHAN_LL_WRITE_FILE)

#define DAEHAN_MAX_RO_PATHS    16
#define DAEHAN_LANDLOCK_EXIT   126

struct daehan_landlock_ruleset_attr {
    uint64_t handled_access_fs;
};

struct daehan_landlock_path_beneath_attr {
    uint64_t allowed_access;
    int32_t parent_fd;
} __attribute__((packed));

static void fail_setup(const char *msg, int err_num) {
    if (err_num != 0) {
        fprintf(stderr, "DAEHAN_LANDLOCK_SETUP_FAILED: %s (errno=%d: %s)\n",
                msg, err_num, strerror(err_num));
    } else {
        fprintf(stderr, "DAEHAN_LANDLOCK_SETUP_FAILED: %s\n", msg);
    }
    _exit(DAEHAN_LANDLOCK_EXIT);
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
        "/.config/daehan",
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
    long abi = syscall(__NR_landlock_create_ruleset, NULL, 0, DAEHAN_LANDLOCK_CREATE_RULESET_VERSION);
    if (abi < 1) {
        return 0;
    }
    if (out_abi != NULL) {
        *out_abi = abi;
    }
    if (abi >= 3) {
        return DAEHAN_LL_FS_ABI_V3_V4;
    }
    if (abi == 2) {
        return DAEHAN_LL_FS_ABI_V2;
    }
    return DAEHAN_LL_FS_ABI_V1;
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

    struct daehan_landlock_path_beneath_attr rule;
    memset(&rule, 0, sizeof(rule));
    rule.allowed_access = access;
    rule.parent_fd = fd;

    int rc = (int)syscall(
        __NR_landlock_add_rule,
        ruleset_fd,
        DAEHAN_LANDLOCK_RULE_PATH_BENEATH,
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
        printf("DAEHAN_LANDLOCK_ABI=%ld\n", abi);
        return 0;
    }

    const char *cwd_path = NULL;
    const char *home_path = NULL;
    const char *ro_paths[DAEHAN_MAX_RO_PATHS];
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
            if (ro_count >= DAEHAN_MAX_RO_PATHS) {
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
        fail_setup("path overlaps Landlock-denied credential directory", 0);
    }
    for (size_t i = 0; i < ro_count; ++i) {
        if (ro_paths[i][0] != '/' || path_is_denied(ro_paths[i])) {
            fail_setup("--ro path must be absolute and non-denied", 0);
        }
    }
    for (int i = target_idx + 1; i < argc; ++i) {
        if (path_is_denied(argv[i])) {
            fail_setup("target argv references Landlock-denied credential path", 0);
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

    struct daehan_landlock_ruleset_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.handled_access_fs = fs_mask;

    int ruleset_fd = (int)syscall(__NR_landlock_create_ruleset, &attr, sizeof(attr), 0);
    if (ruleset_fd < 0) {
        fail_setup("landlock_create_ruleset failed", errno);
    }

    uint64_t rw_dir_access = fs_mask & ~(DAEHAN_LL_MAKE_CHAR | DAEHAN_LL_MAKE_BLOCK);

    /* 1. Required RW isolated sandbox dirs (no symlinks allowed) */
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
            DAEHAN_LL_RO_DIR,
            DAEHAN_LL_RO_EXEC_FILE,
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
                DAEHAN_LL_RO_DIR,
                DAEHAN_LL_RO_EXEC_FILE,
                fs_mask,
                true,
                false
            ) != 0) {
            int saved = errno;
            close(ruleset_fd);
            fail_setup("landlock_add_rule(--ro) failed", saved);
        }
    }

    /* 4. Standard system runtime dirs (read-only + execute; host HOME / .ssh / .config / .env excluded) */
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
                DAEHAN_LL_RO_DIR,
                DAEHAN_LL_RO_EXEC_FILE,
                fs_mask,
                false,
                false
            ) != 0) {
            int saved = errno;
            close(ruleset_fd);
            fail_setup("landlock_add_rule(system_ro_dir) failed", saved);
        }
    }

    /* 5. Essential system read-only config & random files */
    static const char *const ro_data_files[] = {
        "/etc/ld.so.cache",
        "/etc/ld.so.conf",
        "/etc/resolv.conf",
        "/etc/hosts",
        "/etc/nsswitch.conf",
        "/etc/localtime",
        "/dev/zero",
        "/dev/urandom",
        "/dev/random",
    };
    for (size_t i = 0; i < sizeof(ro_data_files) / sizeof(ro_data_files[0]); ++i) {
        if (add_path_rule(
                ruleset_fd,
                ro_data_files[i],
                DAEHAN_LL_RO_DIR,
                DAEHAN_LL_RO_DATA_FILE,
                fs_mask,
                false,
                false
            ) != 0) {
            int saved = errno;
            close(ruleset_fd);
            fail_setup("landlock_add_rule(system_ro_file) failed", saved);
        }
    }

    /* 6. /dev/null read+write for standard CLI stderr/stdout redirections */
    if (add_path_rule(
            ruleset_fd,
            "/dev/null",
            0,
            DAEHAN_LL_RW_DEV_FILE,
            fs_mask,
            false,
            false
        ) != 0) {
        int saved = errno;
        close(ruleset_fd);
        fail_setup("landlock_add_rule(/dev/null) failed", saved);
    }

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
    return DAEHAN_LANDLOCK_EXIT;
}
