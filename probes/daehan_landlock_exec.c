/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) */
/*
 * DAEHAN — Hardened C11 Linux Kernel Landlock v1..v5+ Execve & TCP Air-Gap Helper
 *
 * Security invariants enforced BEFORE open(..., O_PATH | O_CLOEXEC) (Blocker #2 fix):
 *   - realpath() canonicalization on --cwd, --home, --ro, target binary, and real $HOME.
 *   - Fail-closed (_exit(126)) if canonical --cwd or --home:
 *     (a) equals real $HOME, /, /home, /root, /etc, /var, /tmp, or /proc;
 *     (b) is an ancestor OR descendant of $REAL_HOME/{.ssh,.gnupg,.aws,.config/daehan,
 *         .config/saebyeok} or overlaps .git, .env, tokens.json, tokens.toml;
 *     (c) is a symlink (lstat), has group/world-writable bits ((st_mode & 0022) != 0),
 *         is not a directory, or is not owned by geteuid().
 *   - Landlock ABI v4+ TCP air-gap (BIND_TCP | CONNECT_TCP, 0 rules) + PR_SET_NO_NEW_PRIVS.
 */

#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pwd.h>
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

#define DAEHAN_LANDLOCK_CREATE_RULESET_VERSION (1U << 0)
#define DAEHAN_LANDLOCK_RULE_PATH_BENEATH      1U

#define DAEHAN_LL_FS_ABI_V1    ((1ULL << 13) - 1ULL)
#define DAEHAN_LL_FS_ABI_V2    ((1ULL << 14) - 1ULL)
#define DAEHAN_LL_FS_ABI_V3_V4 ((1ULL << 15) - 1ULL)
#define DAEHAN_LL_FS_ABI_V5    ((1ULL << 16) - 1ULL)

#define DAEHAN_LL_EXECUTE      (1ULL << 0)
#define DAEHAN_LL_WRITE_FILE   (1ULL << 1)
#define DAEHAN_LL_READ_FILE    (1ULL << 2)
#define DAEHAN_LL_READ_DIR     (1ULL << 3)
#define DAEHAN_LL_MAKE_CHAR    (1ULL << 6)
#define DAEHAN_LL_MAKE_BLOCK   (1ULL << 11)

#define DAEHAN_LL_NET_BIND_TCP    (1ULL << 0)
#define DAEHAN_LL_NET_CONNECT_TCP (1ULL << 1)
#define DAEHAN_LL_NET_ABI_V4      (DAEHAN_LL_NET_BIND_TCP | DAEHAN_LL_NET_CONNECT_TCP)

#define DAEHAN_LL_RO_DIR       (DAEHAN_LL_EXECUTE | DAEHAN_LL_READ_FILE | DAEHAN_LL_READ_DIR)
#define DAEHAN_LL_RO_EXEC_FILE (DAEHAN_LL_EXECUTE | DAEHAN_LL_READ_FILE)
#define DAEHAN_LL_RO_DATA_FILE (DAEHAN_LL_READ_FILE)
#define DAEHAN_LL_RW_DEV_FILE  (DAEHAN_LL_READ_FILE | DAEHAN_LL_WRITE_FILE)

#define DAEHAN_MAX_RO_PATHS    16
#define DAEHAN_LANDLOCK_EXIT   126

struct daehan_landlock_ruleset_attr_v1 { uint64_t handled_access_fs; };
struct daehan_landlock_ruleset_attr_v4 { uint64_t handled_access_fs; uint64_t handled_access_net; };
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
    size_t hlen = strlen(haystack), nlen = strlen(needle);
    if (nlen == 0 || hlen < nlen) {
        return false;
    }
    for (size_t i = 0; i + nlen <= hlen; ++i) {
        size_t j = 0;
        for (; j < nlen; ++j) {
            if (tolower((unsigned char)haystack[i + j]) != tolower((unsigned char)needle[j])) {
                break;
            }
        }
        if (j == nlen) {
            return true;
        }
    }
    return false;
}

static bool path_is_equal_or_ancestor(const char *ancestor, const char *target) {
    if (ancestor == NULL || target == NULL || ancestor[0] != '/' || target[0] != '/') {
        return false;
    }
    if (strcmp(ancestor, "/") == 0) {
        return true;
    }
    size_t alen = strlen(ancestor);
    return strncmp(ancestor, target, alen) == 0 && (target[alen] == '\0' || target[alen] == '/');
}

static bool paths_overlap(const char *a, const char *b) {
    return path_is_equal_or_ancestor(a, b) || path_is_equal_or_ancestor(b, a);
}

static bool path_has_denied_token(const char *path) {
    if (path == NULL || path[0] == '\0' || strstr(path, "..") != NULL) {
        return true;
    }
    static const char *const denied[] = {
        "/.ssh", "/.gnupg", "/.aws", "/.config/daehan", "/.config/saebyeok",
        "/.git", "/.env", "tokens.json", "tokens.toml", "models.toml",
        "health_hmac.key", "gate_hmac.key",
    };
    for (size_t i = 0; i < sizeof(denied) / sizeof(denied[0]); ++i) {
        if (ascii_contains_ci(path, denied[i])) {
            return true;
        }
    }
    return false;
}

static size_t collect_real_homes(char homes[2][PATH_MAX]) {
    size_t count = 0;
    const char *env_home = getenv("HOME");
    if (env_home != NULL && env_home[0] == '/' && realpath(env_home, homes[count]) != NULL) {
        count++;
    }
    struct passwd *pw = getpwuid(geteuid());
    if (pw != NULL && pw->pw_dir != NULL && pw->pw_dir[0] == '/') {
        char pw_canon[PATH_MAX];
        if (realpath(pw->pw_dir, pw_canon) != NULL &&
            (count == 0 || strcmp(homes[0], pw_canon) != 0)) {
            snprintf(homes[count++], PATH_MAX, "%s", pw_canon);
        }
    }
    return count;
}

static bool validate_sandbox_dir(
    const char *raw_path,
    const char homes[][PATH_MAX],
    size_t home_count,
    char out_canon[PATH_MAX],
    struct stat *out_st,
    const char **out_reason
) {
    if (raw_path == NULL || raw_path[0] != '/') {
        *out_reason = "sandbox path must be absolute";
        return false;
    }
    /* Strip trailing slashes before lstat() so "/tmp/symlink/" cannot evade S_ISLNK. */
    char trimmed[PATH_MAX];
    size_t rlen = strlen(raw_path);
    if (rlen >= sizeof(trimmed)) {
        *out_reason = "sandbox path exceeds PATH_MAX";
        return false;
    }
    memcpy(trimmed, raw_path, rlen + 1);
    while (rlen > 1 && trimmed[rlen - 1] == '/') {
        trimmed[--rlen] = '\0';
    }

    struct stat lst;
    if (lstat(trimmed, &lst) != 0) {
        *out_reason = "lstat(sandbox dir) failed";
        return false;
    }
    if (S_ISLNK(lst.st_mode) || !S_ISDIR(lst.st_mode)) {
        *out_reason = "sandbox dir must be a real directory (symlinks forbidden)";
        return false;
    }
    if (realpath(trimmed, out_canon) == NULL) {
        *out_reason = "realpath(sandbox dir) failed";
        return false;
    }
    struct stat st;
    if (lstat(out_canon, &st) != 0 || !S_ISDIR(st.st_mode) || S_ISLNK(st.st_mode)) {
        *out_reason = "canonical sandbox dir invalid or symlink";
        return false;
    }
    if (st.st_uid != geteuid()) {
        *out_reason = "sandbox dir is not owned by geteuid()";
        return false;
    }
    if ((st.st_mode & 0022) != 0) {
        *out_reason = "sandbox dir has group/world-writable bits (& 0022 != 0)";
        return false;
    }

    static const char *const forbidden_exact[] = {
        "/", "/home", "/root", "/etc", "/var", "/tmp", "/proc",
    };
    for (size_t i = 0; i < sizeof(forbidden_exact) / sizeof(forbidden_exact[0]); ++i) {
        if (strcmp(out_canon, forbidden_exact[i]) == 0) {
            *out_reason = "canonical sandbox dir equals forbidden system root";
            return false;
        }
    }
    if (path_has_denied_token(trimmed) || path_has_denied_token(out_canon)) {
        *out_reason = "sandbox dir overlaps denied credential/config token";
        return false;
    }

    static const char *const sens_rels[] = {
        ".ssh", ".gnupg", ".aws", ".config/daehan", ".config/saebyeok",
    };
    for (size_t h = 0; h < home_count; ++h) {
        if (strcmp(out_canon, homes[h]) == 0) {
            *out_reason = "canonical sandbox dir equals real $HOME";
            return false;
        }
        for (size_t s = 0; s < sizeof(sens_rels) / sizeof(sens_rels[0]); ++s) {
            char sens[PATH_MAX], sens_canon[PATH_MAX];
            int n = snprintf(sens, sizeof(sens), "%s/%s", homes[h], sens_rels[s]);
            if (n <= 0 || (size_t)n >= sizeof(sens)) {
                *out_reason = "sensitive path buffer overflow";
                return false;
            }
            if (paths_overlap(out_canon, sens) ||
                (realpath(sens, sens_canon) != NULL && paths_overlap(out_canon, sens_canon))) {
                *out_reason = "sandbox dir is ancestor or descendant of sensitive $HOME path";
                return false;
            }
        }
    }

    static const char *const sens_children[] = {
        ".git", ".env", "tokens.json", "tokens.toml", ".ssh", ".gnupg", ".aws",
    };
    for (size_t c = 0; c < sizeof(sens_children) / sizeof(sens_children[0]); ++c) {
        char child[PATH_MAX];
        int n = snprintf(child, sizeof(child), "%s/%s", out_canon, sens_children[c]);
        struct stat cst;
        if (n > 0 && (size_t)n < sizeof(child) && lstat(child, &cst) == 0) {
            *out_reason = "sandbox dir is ancestor of sensitive workspace marker";
            return false;
        }
    }

    if (out_st != NULL) {
        *out_st = st;
    }
    return true;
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
    if (abi >= 5) return DAEHAN_LL_FS_ABI_V5;
    if (abi >= 3) return DAEHAN_LL_FS_ABI_V3_V4;
    return abi == 2 ? DAEHAN_LL_FS_ABI_V2 : DAEHAN_LL_FS_ABI_V1;
}

static int create_landlock_ruleset(long abi, uint64_t fs_mask) {
    if (abi >= 4) {
        struct daehan_landlock_ruleset_attr_v4 attr4 = { fs_mask, DAEHAN_LL_NET_ABI_V4 };
        return (int)syscall(__NR_landlock_create_ruleset, &attr4, sizeof(attr4), 0);
    }
    struct daehan_landlock_ruleset_attr_v1 attr1 = { fs_mask };
    return (int)syscall(__NR_landlock_create_ruleset, &attr1, sizeof(attr1), 0);
}

static int add_path_rule(
    int ruleset_fd,
    const char *path,
    uint64_t dir_access,
    uint64_t file_access,
    uint64_t fs_mask,
    bool required,
    bool nofollow,
    const struct stat *expected_dir_st
) {
    int flags = O_PATH | O_CLOEXEC | (nofollow ? O_NOFOLLOW : 0);
    errno = 0;
    int fd = open(path, flags);
    if (fd < 0) {
        int e = errno;
        return (!required && (e == ENOENT || e == ENOTDIR || e == EACCES || e == ELOOP)) ? 0 : -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int saved = errno;
        close(fd);
        errno = saved;
        return -1;
    }
    if (expected_dir_st != NULL &&
        (!S_ISDIR(st.st_mode) || st.st_dev != expected_dir_st->st_dev ||
         st.st_ino != expected_dir_st->st_ino || st.st_uid != geteuid() ||
         (st.st_mode & 0022) != 0)) {
        close(fd);
        errno = EACCES;
        return -1;
    }
    uint64_t access = S_ISDIR(st.st_mode) ? (dir_access & fs_mask) : (file_access & fs_mask);
    if (access == 0) {
        close(fd);
        if (required) { errno = EINVAL; return -1; }
        return 0;
    }
    struct daehan_landlock_path_beneath_attr rule = { access, fd };
    int rc = (int)syscall(__NR_landlock_add_rule, ruleset_fd, DAEHAN_LANDLOCK_RULE_PATH_BENEATH, &rule, 0);
    int saved = errno;
    close(fd);
    errno = saved;
    return rc;
}

static int run_sim_selftest(void) {
    char root_tpl[] = "/tmp/daehan_ll_sim_XXXXXX";
    if (mkdtemp(root_tpl) == NULL || chmod(root_tpl, 0700) != 0) {
        fail_setup("sim mkdtemp/chmod failed", errno);
    }
    char sim_home[PATH_MAX], sim_ssh[PATH_MAX], sim_ssh_sub[PATH_MAX];
    char ok_dir[PATH_MAX], world_dir[PATH_MAX], sym_link[PATH_MAX], sym_nested[PATH_MAX];
    char git_holder[PATH_MAX], git_marker[PATH_MAX];
    snprintf(sim_home, sizeof(sim_home), "%s/fake_home", root_tpl);
    snprintf(sim_ssh, sizeof(sim_ssh), "%s/fake_home/.ssh", root_tpl);
    snprintf(sim_ssh_sub, sizeof(sim_ssh_sub), "%s/fake_home/.ssh/keys", root_tpl);
    snprintf(ok_dir, sizeof(ok_dir), "%s/safe_sandbox", root_tpl);
    snprintf(world_dir, sizeof(world_dir), "%s/world_0777", root_tpl);
    snprintf(sym_link, sizeof(sym_link), "%s/link_to_ssh", root_tpl);
    snprintf(sym_nested, sizeof(sym_nested), "%s/link_to_ssh/keys", root_tpl);
    snprintf(git_holder, sizeof(git_holder), "%s/repo_dir", root_tpl);
    snprintf(git_marker, sizeof(git_marker), "%s/repo_dir/.git", root_tpl);

    bool ok_setup = mkdir(sim_home, 0700) == 0 && mkdir(sim_ssh, 0700) == 0 &&
                    mkdir(sim_ssh_sub, 0700) == 0 && mkdir(ok_dir, 0700) == 0 &&
                    mkdir(world_dir, 0777) == 0 && chmod(world_dir, 0777) == 0 &&
                    symlink(sim_ssh, sym_link) == 0 && mkdir(git_holder, 0700) == 0 &&
                    mkdir(git_marker, 0700) == 0;
    char homes[1][PATH_MAX], canon[PATH_MAX];
    if (!ok_setup || realpath(sim_home, homes[0]) == NULL) {
        fail_setup("sim fixture creation failed", errno);
    }

    const char *reason = "";
    bool pass = true;
    if (!validate_sandbox_dir(ok_dir, homes, 1, canon, NULL, &reason)) {
        fprintf(stderr, "SIM FAIL: safe_sandbox rejected: %s\n", reason);
        pass = false;
    }
    const char *must_reject[] = {
        root_tpl, sim_home, sim_ssh_sub, sym_link, sym_nested, world_dir, "/tmp", "/", git_holder,
    };
    for (size_t i = 0; i < sizeof(must_reject) / sizeof(must_reject[0]); ++i) {
        if (validate_sandbox_dir(must_reject[i], homes, 1, canon, NULL, &reason)) {
            fprintf(stderr, "SIM FAIL: '%s' was NOT rejected\n", must_reject[i]);
            pass = false;
        }
    }
    if (DAEHAN_LL_NET_ABI_V4 != 3ULL) {
        fprintf(stderr, "SIM FAIL: invalid LANDLOCK_ACCESS_NET ABI v4 mask\n");
        pass = false;
    }

    rmdir(git_marker); rmdir(git_holder); unlink(sym_link); rmdir(world_dir);
    rmdir(ok_dir); rmdir(sim_ssh_sub); rmdir(sim_ssh); rmdir(sim_home); rmdir(root_tpl);
    if (!pass) {
        _exit(DAEHAN_LANDLOCK_EXIT);
    }
    printf("DAEHAN_LANDLOCK_SIM_PASS (realpath+ancestor+symlink+0777+net_airgap)\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--check-abi") == 0) {
        long abi = 0;
        if (query_landlock_fs_mask(&abi) == 0 || abi < 1) {
            fail_setup("kernel Landlock LSM unavailable", errno);
        }
        printf("DAEHAN_LANDLOCK_ABI=%ld NET_TCP_AIRGAP=%d\n", abi, abi >= 4 ? 1 : 0);
        return 0;
    }
    if (argc == 3 && strcmp(argv[1], "--mode") == 0 && strcmp(argv[2], "sim") == 0) {
        return run_sim_selftest();
    }

    const char *cwd_path = NULL, *home_path = NULL;
    const char *ro_paths[DAEHAN_MAX_RO_PATHS];
    size_t ro_count = 0;
    int target_idx = -1;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--") == 0) { target_idx = i + 1; break; }
        if (strcmp(argv[i], "--cwd") == 0 && i + 1 < argc) cwd_path = argv[++i];
        else if (strcmp(argv[i], "--home") == 0 && i + 1 < argc) home_path = argv[++i];
        else if (strcmp(argv[i], "--ro") == 0 && i + 1 < argc) {
            if (ro_count >= DAEHAN_MAX_RO_PATHS) fail_setup("too many --ro paths", 0);
            ro_paths[ro_count++] = argv[++i];
        } else {
            fail_setup("invalid argument syntax", 0);
        }
    }
    if (cwd_path == NULL || home_path == NULL || target_idx < 0 || target_idx >= argc) {
        fail_setup("missing --cwd, --home, or target binary after --", 0);
    }

    char real_homes[2][PATH_MAX], cwd_canon[PATH_MAX], home_canon[PATH_MAX], target_canon[PATH_MAX];
    size_t real_home_count = collect_real_homes(real_homes);
    struct stat cwd_st, home_st;
    const char *reason = "";
    if (!validate_sandbox_dir(cwd_path, real_homes, real_home_count, cwd_canon, &cwd_st, &reason)) {
        fail_setup(reason, 0);
    }
    if (!validate_sandbox_dir(home_path, real_homes, real_home_count, home_canon, &home_st, &reason)) {
        fail_setup(reason, 0);
    }
    const char *target_bin = argv[target_idx];
    if (target_bin[0] != '/' || realpath(target_bin, target_canon) == NULL ||
        path_has_denied_token(target_bin) || path_has_denied_token(target_canon)) {
        fail_setup("target binary must be absolute, canonical, and non-denied", errno);
    }
    char ro_canons[DAEHAN_MAX_RO_PATHS][PATH_MAX];
    for (size_t i = 0; i < ro_count; ++i) {
        if (ro_paths[i][0] != '/' || realpath(ro_paths[i], ro_canons[i]) == NULL ||
            path_has_denied_token(ro_paths[i]) || path_has_denied_token(ro_canons[i])) {
            fail_setup("--ro path must be absolute, canonical, and non-denied", errno);
        }
    }
    for (int i = target_idx + 1; i < argc; ++i) {
        if (path_has_denied_token(argv[i])) {
            fail_setup("target argv references Landlock-denied credential or config path", 0);
        }
    }

    long abi = 0;
    uint64_t fs_mask = query_landlock_fs_mask(&abi);
    if (fs_mask == 0 || abi < 1) fail_setup("kernel Landlock LSM unavailable", errno);
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) fail_setup("prctl(NO_NEW_PRIVS) failed", errno);
    int ruleset_fd = create_landlock_ruleset(abi, fs_mask);
    if (ruleset_fd < 0) fail_setup("landlock_create_ruleset failed", errno);

    uint64_t rw_dir = fs_mask & ~(DAEHAN_LL_MAKE_CHAR | DAEHAN_LL_MAKE_BLOCK);
    if (add_path_rule(ruleset_fd, cwd_canon, rw_dir, 0, fs_mask, true, true, &cwd_st) != 0 ||
        add_path_rule(ruleset_fd, home_canon, rw_dir, 0, fs_mask, true, true, &home_st) != 0 ||
        add_path_rule(ruleset_fd, target_canon, DAEHAN_LL_RO_DIR, DAEHAN_LL_RO_EXEC_FILE, fs_mask, true, false, NULL) != 0) {
        int saved = errno; close(ruleset_fd); fail_setup("landlock_add_rule(primary) failed", saved);
    }
    for (size_t i = 0; i < ro_count; ++i) {
        if (add_path_rule(ruleset_fd, ro_canons[i], DAEHAN_LL_RO_DIR, DAEHAN_LL_RO_EXEC_FILE, fs_mask, true, false, NULL) != 0) {
            int saved = errno; close(ruleset_fd); fail_setup("landlock_add_rule(--ro) failed", saved);
        }
    }

    static const char *const ro_dirs[] = {
        "/usr", "/bin", "/sbin", "/lib", "/lib64", "/lib32",
        "/etc/ssl", "/etc/ca-certificates", "/etc/ld.so.conf.d", "/etc/alternatives", "/proc/self",
    };
    for (size_t i = 0; i < sizeof(ro_dirs) / sizeof(ro_dirs[0]); ++i) {
        if (add_path_rule(ruleset_fd, ro_dirs[i], DAEHAN_LL_RO_DIR, DAEHAN_LL_RO_EXEC_FILE, fs_mask, false, false, NULL) != 0) {
            int saved = errno; close(ruleset_fd); fail_setup("landlock_add_rule(ro_dir) failed", saved);
        }
    }
    static const char *const ro_files[] = {
        "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/localtime",
        "/dev/zero", "/dev/urandom", "/dev/random",
    };
    for (size_t i = 0; i < sizeof(ro_files) / sizeof(ro_files[0]); ++i) {
        if (add_path_rule(ruleset_fd, ro_files[i], DAEHAN_LL_RO_DIR, DAEHAN_LL_RO_DATA_FILE, fs_mask, false, false, NULL) != 0) {
            int saved = errno; close(ruleset_fd); fail_setup("landlock_add_rule(ro_file) failed", saved);
        }
    }
    if (add_path_rule(ruleset_fd, "/dev/null", 0, DAEHAN_LL_RW_DEV_FILE, fs_mask, false, false, NULL) != 0) {
        int saved = errno; close(ruleset_fd); fail_setup("landlock_add_rule(/dev/null) failed", saved);
    }

    if (syscall(__NR_landlock_restrict_self, ruleset_fd, 0) != 0) {
        int saved = errno; close(ruleset_fd); fail_setup("landlock_restrict_self failed", saved);
    }
    close(ruleset_fd);
    if (chdir(cwd_canon) != 0) fail_setup("chdir(--cwd) failed", errno);
    execv(target_canon, &argv[target_idx]);
    fail_setup("execv(target_bin) failed", errno);
    return DAEHAN_LANDLOCK_EXIT;
}
