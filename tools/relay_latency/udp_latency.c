/* One-way latency of the relay's 32-byte packet on one host, in C, with no Python in the path.
 *
 *   cc -O2 -o udp_latency tools/relay_latency/udp_latency.c
 *   ./udp_latency [-r receivers] [-n packets] [-b per_period] [-i period_ns] [-u] [-p port] [-o prefix]
 *
 * The sender sends b packets every period (default one packet per 41.94304 ms frame) to one multicast group on
 * loopback, or with -u to a unicast fan-out list of the receivers. Each receiver is its own process, blocks in
 * recv() and records the CLOCK_MONOTONIC time of arrival minus the send time carried in the packet. Each writes
 * its latencies, int64 ns, to <prefix>.<i>; latency.py summarises them. -i 0 sends back to back.
 */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef IP_MULTICAST_ALL
#define IP_MULTICAST_ALL 49
#endif

static int64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static void die(const char *what) {
    perror(what);
    exit(2);
}

static int receiver(int i, int unicast, int port, long n, const char *prefix, int ready_fd) {
    int s = socket(AF_INET, SOCK_DGRAM, 0);
    int one = 1, zero = 0, rcvbuf = 1 << 20;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    setsockopt(s, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof rcvbuf);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(unicast ? port + 1 + i : port)};
    a.sin_addr.s_addr = unicast ? inet_addr("127.0.0.1") : htonl(INADDR_ANY);
    if (!unicast)
        setsockopt(s, IPPROTO_IP, IP_MULTICAST_ALL, &zero, sizeof zero);
    if (bind(s, (struct sockaddr *)&a, sizeof a))
        die("bind");
    if (!unicast) {
        struct ip_mreq m = {.imr_multiaddr.s_addr = inet_addr("239.77.0.29"), .imr_interface.s_addr = inet_addr("127.0.0.1")};
        if (setsockopt(s, IPPROTO_IP, IP_ADD_MEMBERSHIP, &m, sizeof m))
            die("IP_ADD_MEMBERSHIP");
    }
    struct timeval tv = {.tv_sec = 2};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    int64_t *lat = malloc(sizeof(int64_t) * n);
    long got = 0;
    if (write(ready_fd, "r", 1) != 1)
        die("ready");
    close(ready_fd);
    unsigned char buf[64];
    while (got < n) {
        ssize_t k = recv(s, buf, sizeof buf, 0);
        int64_t t = now_ns();
        if (k < 0)
            break;  /* 2 s with nothing: the sender is done */
        if (k != 32)
            continue;
        int64_t sent;
        memcpy(&sent, buf + 24, 8);
        lat[got++] = t - sent;
    }
    char path[512];
    snprintf(path, sizeof path, "%s.%d", prefix, i);
    FILE *f = fopen(path, "wb");
    if (!f)
        die(path);
    fwrite(lat, sizeof(int64_t), got, f);
    fclose(f);
    return 0;
}

int main(int argc, char **argv) {
    int receivers = 15, unicast = 0, port = 37000, per = 1, opt;
    long n = 2000;
    int64_t period = 41943040;
    const char *prefix = "udp_latency";
    while ((opt = getopt(argc, argv, "r:n:b:i:up:o:")) != -1) {
        switch (opt) {
        case 'r': receivers = atoi(optarg); break;
        case 'n': n = atol(optarg); break;
        case 'b': per = atoi(optarg); break;
        case 'i': period = atoll(optarg); break;
        case 'u': unicast = 1; break;
        case 'p': port = atoi(optarg); break;
        case 'o': prefix = optarg; break;
        default:
            fprintf(stderr, "usage: %s [-r receivers] [-n packets] [-b per_period] [-i period_ns] [-u] [-p port] "
                            "[-o prefix]\n", argv[0]);
            return 2;
        }
    }
    if (receivers < 1 || receivers > 1000 || n < 1 || per < 1) {
        fprintf(stderr, "need 1 to 1000 receivers, n >= 1 and b >= 1\n");
        return 2;
    }
    int fds[2];
    if (pipe(fds))
        die("pipe");
    for (int i = 0; i < receivers; i++) {
        if (fork() == 0) {
            close(fds[0]);
            return receiver(i, unicast, port, n, prefix, fds[1]);
        }
    }
    close(fds[1]);
    char c;
    for (int i = 0; i < receivers; i++)
        if (read(fds[0], &c, 1) != 1)
            die("receiver start");
    usleep(100000);

    int s = socket(AF_INET, SOCK_DGRAM, 0);
    unsigned char ttl = 0, loop = 1;
    struct in_addr lo = {.s_addr = inet_addr("127.0.0.1")};
    setsockopt(s, IPPROTO_IP, IP_MULTICAST_IF, &lo, sizeof lo);
    setsockopt(s, IPPROTO_IP, IP_MULTICAST_TTL, &ttl, sizeof ttl);
    setsockopt(s, IPPROTO_IP, IP_MULTICAST_LOOP, &loop, sizeof loop);
    int ndest = unicast ? receivers : 1;
    struct sockaddr_in *dest = calloc((size_t)ndest, sizeof *dest);
    for (int i = 0; i < ndest; i++) {
        dest[i].sin_family = AF_INET;
        dest[i].sin_port = htons(unicast ? port + 1 + i : port);
        dest[i].sin_addr.s_addr = inet_addr(unicast ? "127.0.0.1" : "239.77.0.29");
    }
    unsigned char pkt[32] = {0x4D, 0x52, 3, 2, 29, 3};
    long sent = 0, dropped = 0;
    struct timespec next;
    clock_gettime(CLOCK_MONOTONIC, &next);
    for (long seq = 0; seq < n;) {
        if (period > 0) {
            int64_t t = (int64_t)next.tv_sec * 1000000000LL + next.tv_nsec + period;
            next.tv_sec = t / 1000000000LL;
            next.tv_nsec = t % 1000000000LL;
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL);
        }
        for (int b = 0; b < per && seq < n; b++, seq++) {
            memcpy(pkt + 16, &seq, 8);
            for (int i = 0; i < ndest; i++) {
                int64_t t = now_ns();
                memcpy(pkt + 24, &t, 8);
                if (sendto(s, pkt, sizeof pkt, MSG_DONTWAIT, (struct sockaddr *)&dest[i], sizeof dest[i]) == sizeof pkt)
                    sent++;
                else
                    dropped++;
            }
        }
    }
    for (int i = 0; i < receivers; i++)
        wait(NULL);
    printf("sent %ld dropped %ld\n", sent, dropped);
    return 0;
}
