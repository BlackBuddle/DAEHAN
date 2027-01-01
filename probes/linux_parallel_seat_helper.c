/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) */
/*
 * DAEHAN v4.2 — Bounded Pure-C11 Linux Parallel Seat & PTY Helper
 *
 * Provides real POSIX PTY allocation (posix_openpt / grantpt / unlockpt / ptsname;
 * zero extra -lutil link flags required) and isolated WAYLAND_DISPLAY=daehan-virt-N /
 * ID_SEAT=seat_daehan child execution over a strict stdin/stdout line protocol
 * (0 shell calls, clean SIGTERM -> SIGKILL + waitpid reap on exit).
 *
 * Modes:
 *   1. --probe-compositor
 *        Checks availability of headless Wayland compositors (`weston`, `cage`) via
 *        direct PATH access(X_OK) probing (zero shell calls) and prints JSON status.
 *   2. --mode pty|wayland --display <daehan-virt-N> --seat <seat_daehan> -- <prog> [args...]
 *        Spawns <prog> inside an isolated POSIX PTY + non-seat0 environment and bridges
 *        line commands (`SENDLINE <text>`, `SENDBYTES <hex>`, `KEYCHORD <keys>`, `QUIT`).
 *
 * Build:
 *   gcc -std=c11 -O2 -Wall -Wextra -Werror -o /tmp/linux_parallel_seat_helper \
 *       probes/linux_parallel_seat_helper.c
 */

#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#define DAEHAN_LINE_BUF_BYTES 8192
#define DAEHAN_REAP_POLL_ITERS 20
#define DAEHAN_REAP_POLL_US    5000

static volatile sig_atomic_t g_stop_requested = 0;

static void on_termination_signal(int sig) {
    (void)sig;
    g_stop_requested = 1;
}

static bool binary_on_path(const char *name) {
    const char *path_env = getenv("PATH");
    if (!path_env || path_env[0] == '\0') {
        path_env = "/usr/local/bin:/usr/bin:/bin";
    }
    char candidate[PATH_MAX];
    const char *p = path_env;
    while (*p != '\0') {
        const char *colon = strchr(p, ':');
        size_t dir_len = colon ? (size_t)(colon - p) : strlen(p);
        if (dir_len > 0 && dir_len + 1 + strlen(name) + 1 < sizeof(candidate)) {
            memcpy(candidate, p, dir_len);
            candidate[dir_len] = '/';
            strcpy(candidate + dir_len + 1, name);
            if (access(candidate, X_OK) == 0) {
                return true;
            }
        }
        if (!colon) {
            break;
        }
        p = colon + 1;
    }
    return false;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static ssize_t write_all_fd(int fd, const uint8_t *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, buf + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                struct pollfd pfd = { .fd = fd, .events = POLLOUT, .revents = 0 };
                if (poll(&pfd, 1, 200) <= 0) {
                    return -1;
                }
                continue;
            }
            return -1;
        }
        sent += (size_t)n;
    }
    return (ssize_t)sent;
}

static void handle_control_line(int master_fd, const char *line, bool *quit_flag) {
    if (strcmp(line, "QUIT") == 0) {
        *quit_flag = true;
        return;
    }
    if (strncmp(line, "SENDLINE ", 9) == 0) {
        const char *text = line + 9;
        size_t len = strlen(text);
        if (len > 0) {
            (void)write_all_fd(master_fd, (const uint8_t *)text, len);
        }
        uint8_t nl = '\n';
        (void)write_all_fd(master_fd, &nl, 1);
        return;
    }
    if (strncmp(line, "SENDBYTES ", 10) == 0) {
        const char *hex = line + 10;
        uint8_t out[DAEHAN_LINE_BUF_BYTES / 2];
        size_t out_len = 0;
        size_t i = 0;
        while (hex[i] != '\0' && out_len < sizeof(out)) {
            while (hex[i] != '\0' && isspace((unsigned char)hex[i])) {
                i++;
            }
            if (hex[i] == '\0' || hex[i + 1] == '\0') {
                break;
            }
            int hi = hex_nibble(hex[i]);
            int lo = hex_nibble(hex[i + 1]);
            if (hi < 0 || lo < 0) {
                return;
            }
            out[out_len++] = (uint8_t)((hi << 4) | lo);
            i += 2;
        }
        if (out_len > 0) {
            (void)write_all_fd(master_fd, out, out_len);
        }
        return;
    }
    if (strncmp(line, "KEYCHORD ", 9) == 0) {
        const char *chord = line + 9;
        if (strcasecmp(chord, "ctrl+c") == 0) {
            uint8_t b = 0x03;
            (void)write_all_fd(master_fd, &b, 1);
        } else if (strcasecmp(chord, "ctrl+d") == 0) {
            uint8_t b = 0x04;
            (void)write_all_fd(master_fd, &b, 1);
        } else if (strcasecmp(chord, "enter") == 0 || strcasecmp(chord, "return") == 0) {
            uint8_t b = '\n';
            (void)write_all_fd(master_fd, &b, 1);
        } else if (strcasecmp(chord, "tab") == 0) {
            uint8_t b = '\t';
            (void)write_all_fd(master_fd, &b, 1);
        } else if (strcasecmp(chord, "esc") == 0 || strcasecmp(chord, "escape") == 0) {
            uint8_t b = 0x1B;
            (void)write_all_fd(master_fd, &b, 1);
        } else {
            (void)write_all_fd(master_fd, (const uint8_t *)chord, strlen(chord));
            uint8_t nl = '\n';
            (void)write_all_fd(master_fd, &nl, 1);
        }
    }
}

static void reap_child_clean(pid_t child_pid) {
    if (child_pid <= 0) {
        return;
    }
    int status = 0;
    if (waitpid(child_pid, &status, WNOHANG) == child_pid) {
        return;
    }
    (void)kill(child_pid, SIGTERM);
    for (int i = 0; i < DAEHAN_REAP_POLL_ITERS; i++) {
        if (waitpid(child_pid, &status, WNOHANG) == child_pid) {
            return;
        }
        usleep(DAEHAN_REAP_POLL_US);
    }
    (void)kill(child_pid, SIGKILL);
    (void)waitpid(child_pid, &status, 0);
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--probe-compositor") == 0) {
        bool has_weston = binary_on_path("weston");
        bool has_cage = binary_on_path("cage");
        printf(
            "{\"weston\":%s,\"cage\":%s,\"pty_ready\":true}\n",
            has_weston ? "true" : "false",
            has_cage ? "true" : "false"
        );
        fflush(stdout);
        return 0;
    }

    const char *mode = "pty";
    const char *display = "daehan-virt-1";
    const char *seat = "seat_daehan";
    int cmd_start = -1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--") == 0) {
            cmd_start = i + 1;
            break;
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode = argv[++i];
        } else if (strcmp(argv[i], "--display") == 0 && i + 1 < argc) {
            display = argv[++i];
        } else if (strcmp(argv[i], "--seat") == 0 && i + 1 < argc) {
            seat = argv[++i];
        }
    }

    if (cmd_start < 0 || cmd_start >= argc) {
        fprintf(stderr, "usage: %s --mode pty|wayland --display <disp> --seat <seat> -- <prog> [args...]\n", argv[0]);
        return 2;
    }
    if (strcmp(mode, "pty") != 0 && strcmp(mode, "wayland") != 0) {
        fprintf(stderr, "invalid --mode '%s' (expected pty or wayland)\n", mode);
        return 2;
    }
    if (strcasecmp(seat, "seat0") == 0) {
        fprintf(stderr, "refusing to run parallel workspace on seat0\n");
        return 3;
    }

    signal(SIGTERM, on_termination_signal);
    signal(SIGINT, on_termination_signal);
    signal(SIGPIPE, SIG_IGN);

    int master_fd = posix_openpt(O_RDWR | O_NOCTTY);
    if (master_fd < 0) {
        perror("posix_openpt");
        return 4;
    }
    if (grantpt(master_fd) != 0 || unlockpt(master_fd) != 0) {
        perror("grantpt/unlockpt");
        close(master_fd);
        return 4;
    }
    char *slave_path = ptsname(master_fd);
    if (!slave_path) {
        perror("ptsname");
        close(master_fd);
        return 4;
    }

    pid_t child_pid = fork();
    if (child_pid < 0) {
        perror("fork");
        close(master_fd);
        return 5;
    }

    if (child_pid == 0) {
        (void)setsid();
        int slave_fd = open(slave_path, O_RDWR);
        if (slave_fd < 0) {
            _exit(126);
        }
#ifdef TIOCSCTTY
        (void)ioctl(slave_fd, TIOCSCTTY, 0);
#endif
        (void)dup2(slave_fd, STDIN_FILENO);
        (void)dup2(slave_fd, STDOUT_FILENO);
        (void)dup2(slave_fd, STDERR_FILENO);
        if (slave_fd > STDERR_FILENO) {
            close(slave_fd);
        }
        close(master_fd);

        setenv("WAYLAND_DISPLAY", display, 1);
        setenv("ID_SEAT", seat, 1);
        setenv("DAEHAN_SEAT0_ISOLATED", "1", 1);
        if (strcmp(mode, "wayland") == 0) {
            setenv("DAEHAN_HEADLESS_WAYLAND", "1", 1);
        }

        execvp(argv[cmd_start], &argv[cmd_start]);
        _exit(127);
    }

    int mflags = fcntl(master_fd, F_GETFL, 0);
    if (mflags >= 0) {
        (void)fcntl(master_fd, F_SETFL, mflags | O_NONBLOCK);
    }
    int iflags = fcntl(STDIN_FILENO, F_GETFL, 0);
    if (iflags >= 0) {
        (void)fcntl(STDIN_FILENO, F_SETFL, iflags | O_NONBLOCK);
    }

    char in_line[DAEHAN_LINE_BUF_BYTES];
    size_t in_len = 0;
    char pty_buf[4096];
    bool quit = false;
    bool stdin_eof = false;

    while (!quit && !g_stop_requested) {
        int st = 0;
        if (waitpid(child_pid, &st, WNOHANG) == child_pid) {
            child_pid = -1;
            break;
        }

        struct pollfd pfds[2];
        pfds[0].fd = master_fd;
        pfds[0].events = POLLIN;
        pfds[0].revents = 0;
        pfds[1].fd = stdin_eof ? -1 : STDIN_FILENO;
        pfds[1].events = POLLIN;
        pfds[1].revents = 0;

        int rc = poll(pfds, 2, 25);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (rc == 0) {
            continue;
        }

        if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
            ssize_t n = read(master_fd, pty_buf, sizeof(pty_buf));
            if (n > 0) {
                (void)fwrite(pty_buf, 1, (size_t)n, stdout);
                fflush(stdout);
            } else if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                break;
            }
        }

        if (!stdin_eof && (pfds[1].revents & (POLLIN | POLLHUP))) {
            char tmp[1024];
            ssize_t n = read(STDIN_FILENO, tmp, sizeof(tmp));
            if (n == 0) {
                stdin_eof = true;
                quit = true;
            } else if (n > 0) {
                for (ssize_t i = 0; i < n; i++) {
                    char ch = tmp[i];
                    if (ch == '\r') {
                        continue;
                    }
                    if (ch == '\n') {
                        in_line[in_len] = '\0';
                        handle_control_line(master_fd, in_line, &quit);
                        in_len = 0;
                        if (quit) {
                            break;
                        }
                    } else if (in_len + 1 < sizeof(in_line)) {
                        in_line[in_len++] = ch;
                    }
                }
            } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                stdin_eof = true;
                quit = true;
            }
        }
    }

    close(master_fd);
    reap_child_clean(child_pid);
    return 0;
}
