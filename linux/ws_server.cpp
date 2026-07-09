#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ws_server.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <poll.h>
#include <fcntl.h>
#include <openssl/sha.h>
#include <time.h>

// ============================================================================
// Base64 encoding
// ============================================================================
static const char b64_table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static void base64_encode(const uint8_t *in, int in_len, char *out) {
    int i, j = 0;
    for (i = 0; i < in_len; i += 3) {
        int a = in[i];
        int b = (i + 1 < in_len) ? in[i + 1] : 0;
        int c = (i + 2 < in_len) ? in[i + 2] : 0;
        out[j++] = b64_table[(a >> 2) & 0x3F];
        out[j++] = b64_table[((a << 4) | (b >> 4)) & 0x3F];
        out[j++] = (i + 1 < in_len) ? b64_table[((b << 2) | (c >> 6)) & 0x3F] : '=';
        out[j++] = (i + 2 < in_len) ? b64_table[c & 0x3F] : '=';
    }
    out[j] = 0;
}

// ============================================================================
// WebSocket server implementation
// ============================================================================

static int make_socket_nonblocking(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) return -1;
    return fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

int ws_init(WSServer *ws, int port) {
    memset(ws, 0, sizeof(*ws));
    ws->port = port;
    ws->last_client_index = -1;
    ws->listen_fd = -1;

    ws->listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (ws->listen_fd < 0) { perror("socket"); return -1; }

    int opt = 1;
    setsockopt(ws->listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#ifdef SO_REUSEPORT
    setsockopt(ws->listen_fd, SOL_SOCKET, SO_REUSEPORT, &opt, sizeof(opt));
#endif

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(port);

    int bind_ok = 0;
    for (int attempt = 0; attempt < 20; attempt++) {
        if (bind(ws->listen_fd, (struct sockaddr*)&addr, sizeof(addr)) == 0) {
            bind_ok = 1;
            break;
        }
        if (errno != EADDRINUSE) {
            perror("bind");
            close(ws->listen_fd);
            ws->listen_fd = -1;
            return -1;
        }
        fprintf(stderr, "[WS] port %d busy, retry %d/20\n", port, attempt + 1);
        usleep(250000);
    }
    if (!bind_ok) {
        perror("bind");
        close(ws->listen_fd);
        ws->listen_fd = -1;
        return -1;
    }

    if (listen(ws->listen_fd, 8) < 0) {
        perror("listen"); close(ws->listen_fd); ws->listen_fd = -1; return -1;
    }

    if (make_socket_nonblocking(ws->listen_fd) < 0) {
        close(ws->listen_fd); ws->listen_fd = -1; return -1;
    }

    printf("[WS] WebSocket server listening on port %d\n", port);

    // Self-tests for SHA-1 + Base64
    // Test 1: SHA-1("abc") = a9993e364706816aba3e25717850c26c9cd0d89d
    {
        uint8_t d[20];
        SHA1((const unsigned char*)"abc", 3, d);
        char hex[48];
        char expected_hex[] = "a9993e364706816aba3e25717850c26c9cd0d89d";
        for (int i = 0; i < 20; i++) sprintf(hex + i*2, "%02x", d[i]);
        hex[40] = 0;
        printf("[WS] SHA-1(\"abc\") = %s [%s]\n", hex, strcmp(hex, expected_hex) == 0 ? "PASS" : "FAIL");
    }
    // Test 2: SHA-1 56-byte multi-block test
    {
        const char *msg = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        uint8_t d[20];
        SHA1((const unsigned char*)msg, strlen(msg), d);
        char hex[48];
        char expected_hex[] = "84983e441c3bd26ebaae4aa1f95129e5e54670f1";
        for (int i = 0; i < 20; i++) sprintf(hex + i*2, "%02x", d[i]);
        hex[40] = 0;
        printf("[WS] SHA-1(56B msg) = %s [%s]\n", hex, strcmp(hex, expected_hex) == 0 ? "PASS" : "FAIL");
    }
    // Test 3: SHA-1 multi-block (>64 bytes)
    {
        char msg[1000];
        memset(msg, 'a', 1000);
        uint8_t d[20];
        SHA1((const unsigned char*)msg, 1000, d);
        char hex[48];
        char expected_hex[] = "b858f294931228bd89f2f1a85e6c91ff52a0d5a2";
        for (int i = 0; i < 20; i++) sprintf(hex + i*2, "%02x", d[i]);
        hex[40] = 0;
        printf("[WS] SHA-1(1000 'a') = %s [%s]\n", hex, strcmp(hex, expected_hex) == 0 ? "PASS" : "FAIL");
    }
    // Test 4: RFC 6455 WebSocket accept
    {
        const char *test_key = "dGhlIHNhbXBsZSBub25jZQ==";
        const char *expected_accept = "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=";
        char combined[256];
        int tkl = strlen(test_key);
        memcpy(combined, test_key, tkl);
        memcpy(combined + tkl, "258EAFA5-E914-47DA-95CA-C5AB0DC85B11", 36);
        uint8_t tdigest[20];
        SHA1((const unsigned char*)combined, tkl + 36, tdigest);
        char tb64[64];
        base64_encode(tdigest, 20, tb64);
        printf("[WS] WS accept = \"%s\" expected \"%s\" [%s]\n",
               tb64, expected_accept, strcmp(tb64, expected_accept) == 0 ? "PASS" : "FAIL");
        printf("[WS]   combined(%d): ", tkl + 36);
        for (int i = 0; i < tkl + 36; i++) printf("%02x", (unsigned char)combined[i]);
        printf("\n");
        printf("[WS]   digest: ");
        for (int i = 0; i < 20; i++) printf("%02x", tdigest[i]);
        printf("\n");
    }

    return 0;
}

static int find_free_client(WSServer *ws) {
    for (int i = 0; i < WS_MAX_CLIENTS; i++)
        if (!ws->clients[i].active) return i;
    return -1;
}

static int ws_handshake(int client_fd, const char *key) {
    // Compute Sec-WebSocket-Accept = base64(sha1(key + magic_guid))
    char combined[256];
    int kl = strlen(key);
    if (kl > 200) kl = 200;
    memcpy(combined, key, kl);
    const char *magic = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    int ml = strlen(magic);
    memcpy(combined + kl, magic, ml);

    uint8_t digest[20];
    SHA1((const unsigned char*)combined, kl + ml, digest);

    char b64[64];
    base64_encode(digest, 20, b64);

    printf("[WS] handshake key=\"%s\" accept=\"%s\"\n", key, b64);

    char response[512];
    int n = snprintf(response, sizeof(response),
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: %s\r\n"
        "\r\n", b64);

    // Loop to handle partial write on non-blocking socket
    int total = 0;
    while (total < n) {
        int w = send(client_fd, response + total, n - total, MSG_NOSIGNAL);
        if (w <= 0) {
            if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                struct pollfd pfd = { .fd = client_fd, .events = POLLOUT };
                poll(&pfd, 1, 100);
                continue;
            }
            return -1;
        }
        total += w;
    }
    return 0;
}

static int ws_send_frame(int fd, uint8_t opcode, const uint8_t *data, int len) {
    uint8_t header[14];
    int hdr_len = 0;
    uint64_t payload_len = (uint64_t)len;

    header[hdr_len++] = 0x80 | opcode; // FIN + opcode

    if (payload_len < 126) {
        header[hdr_len++] = (uint8_t)payload_len;
    } else if (payload_len < 65536) {
        header[hdr_len++] = 126;
        header[hdr_len++] = (payload_len >> 8) & 0xFF;
        header[hdr_len++] = payload_len & 0xFF;
    } else {
        header[hdr_len++] = 127;
        for (int i = 7; i >= 0; i--)
            header[hdr_len++] = (payload_len >> (i * 8)) & 0xFF;
    }

    struct iovec iov[2];
    iov[0].iov_base = header;
    iov[0].iov_len = hdr_len;
    iov[1].iov_base = (void*)data;
    iov[1].iov_len = len;

    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = iov;
    msg.msg_iovlen = 2;

    return sendmsg(fd, &msg, MSG_NOSIGNAL);
}

int ws_broadcast_text(WSServer *ws, const char *text, int len) {
    if (len < 0) len = strlen(text);
    int sent = 0;
    for (int i = 0; i < WS_MAX_CLIENTS; i++) {
        if (ws->clients[i].active && ws->clients[i].handshaken) {
            if (ws_send_frame(ws->clients[i].fd, WS_OPCODE_TEXT, (uint8_t*)text, len) >= 0)
                sent++;
        }
    }
    return sent;
}

int ws_broadcast_binary(WSServer *ws, const uint8_t *data, int len) {
    int sent = 0;
    for (int i = 0; i < WS_MAX_CLIENTS; i++) {
        if (ws->clients[i].active && ws->clients[i].handshaken && !ws->clients[i].state_only) {
            if (ws_send_frame(ws->clients[i].fd, WS_OPCODE_BINARY, data, len) >= 0)
                sent++;
        }
    }
    return sent;
}

// WebSocket frame parsing (for incoming masked frames from client)
int ws_parse_frame(const uint8_t *buf, int len, uint8_t *opcode_out,
                   uint8_t *payload_out, int *payload_len_out) {
    if (len < 2) return -1;

    int fin = (buf[0] >> 7) & 1;
    (void)fin; /* FIN flag: 0=more fragments, 1=final frame */
    uint8_t opcode = buf[0] & 0x0F;
    int masked = (buf[1] >> 7) & 1;
    uint64_t payload_len = buf[1] & 0x7F;

    int offset = 2;
    if (payload_len == 126) {
        if (len < 4) return -1;
        payload_len = ((uint64_t)buf[2] << 8) | buf[3];
        offset = 4;
    } else if (payload_len == 127) {
        if (len < 10) return -1;
        payload_len = 0;
        for (int i = 0; i < 8; i++)
            payload_len = (payload_len << 8) | buf[2 + i];
        offset = 10;
    }

    uint8_t mask_key[4] = {0};
    if (masked) {
        if (len < offset + 4) return -1;
        memcpy(mask_key, buf + offset, 4);
        offset += 4;
    }

    if (payload_len >= WS_BUF_SIZE) return -1;
    if ((uint64_t)(len - offset) < payload_len) return -1;

    if (opcode_out) *opcode_out = opcode;
    if (payload_len_out) *payload_len_out = (int)payload_len;

    // Unmask if needed and copy payload
    if (payload_out) {
        for (size_t i = 0; i < payload_len; i++) {
            payload_out[i] = buf[offset + i] ^ (masked ? mask_key[i % 4] : 0);
        }
    }

    return (int)payload_len;
}

int ws_poll(WSServer *ws) {
    ws->last_client_index = -1;
    if (!ws || ws->listen_fd < 0)
        return 0;

    // Accept new connections
    struct sockaddr_in client_addr;
    socklen_t addr_len = sizeof(client_addr);
    int new_fd;
    while ((new_fd = accept(ws->listen_fd, (struct sockaddr*)&client_addr, &addr_len)) > 0) {
        int idx = find_free_client(ws);
        if (idx < 0) {
            printf("[WS] Max clients reached, rejecting %s\n", inet_ntoa(client_addr.sin_addr));
            close(new_fd);
            break;
        }
        make_socket_nonblocking(new_fd);
        ws->clients[idx].fd = new_fd;
        ws->clients[idx].active = 1;
        ws->clients[idx].handshaken = 0;
        ws->clients[idx].state_only = 0;
        printf("[WS] New connection from %s (client %d)\n", inet_ntoa(client_addr.sin_addr), idx);
        break; // accept one at a time
    }

    // Poll each client
    for (int i = 0; i < WS_MAX_CLIENTS; i++) {
        if (!ws->clients[i].active) continue;
        int fd = ws->clients[i].fd;

        struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
        int ret = poll(&pfd, 1, 0);
        if (ret < 0) {
            close(fd); ws->clients[i].active = 0; ws->clients[i].state_only = 0;
            printf("[WS] Client %d disconnected (poll error)\n", i);
            continue;
        }
        if (ret == 0) continue; // nothing readable

        if (pfd.revents & (POLLERR | POLLNVAL)) {
            printf("[WS] Client %d disconnected (revents=0x%x%s%s%s)\n", i, pfd.revents,
                   (pfd.revents & POLLERR) ? " ERR" : "",
                   (pfd.revents & POLLHUP) ? " HUP" : "",
                   (pfd.revents & POLLNVAL) ? " NVAL" : "");
            close(fd); ws->clients[i].active = 0; ws->clients[i].state_only = 0;
            continue;
        }
        if ((pfd.revents & POLLHUP) && !(pfd.revents & POLLIN)) {
            printf("[WS] Client %d disconnected (HUP)\n", i);
            close(fd); ws->clients[i].active = 0; ws->clients[i].state_only = 0;
            continue;
        }

        // Read data
        int n = read(fd, ws->recv_buf, WS_BUF_SIZE - 1);
        if (n <= 0) {
            close(fd); ws->clients[i].active = 0; ws->clients[i].state_only = 0;
            printf("[WS] Client %d disconnected (read error: %s)\n", i,
                   n < 0 ? strerror(errno) : "closed");
            continue;
        }
        ws->recv_buf[n] = '\0';  // prevent strstr from reading into stale data

        // Check if this is an HTTP upgrade request (handshake)
        if (!ws->clients[i].handshaken && memcmp(ws->recv_buf, "GET ", 4) == 0) {
            char *key = strstr((char*)ws->recv_buf, "Sec-WebSocket-Key: ");
            if (key) {
                key += 19;
                char *end = strstr(key, "\r\n");
                if (end) {
                    *end = 0;
                    if (ws_handshake(fd, key) == 0) {
                        ws->clients[i].handshaken = 1;
                        printf("[WS] Client %d handshake complete\n", i);
                    } else {
                        printf("[WS] Client %d handshake failed, closing\n", i);
                        close(fd); ws->clients[i].active = 0; ws->clients[i].handshaken = 0; ws->clients[i].state_only = 0;
                    }
                    continue;
                }
            }
            printf("[WS] Client %d invalid handshake, closing\n", i);
            close(fd); ws->clients[i].active = 0; ws->clients[i].handshaken = 0; ws->clients[i].state_only = 0;
            continue;
        }

        // Not handshaken but data arrived that isn't HTTP — close
        if (!ws->clients[i].handshaken) {
            printf("[WS] Client %d unexpected data before handshake, closing\n", i);
            close(fd); ws->clients[i].active = 0; ws->clients[i].state_only = 0;
            continue;
        }

        // Parse WebSocket frame
        uint8_t opcode, payload[WS_BUF_SIZE];
        int payload_len;
        int r = ws_parse_frame(ws->recv_buf, n, &opcode, payload, &payload_len);
        if (r < 0) {
            printf("[WS] Client %d invalid frame, closing\n", i);
            close(fd); ws->clients[i].active = 0; ws->clients[i].state_only = 0;
            continue;
        }

        // Handle control frames
        if (opcode == WS_OPCODE_CLOSE) {
            close(fd); ws->clients[i].active = 0; ws->clients[i].state_only = 0;
            printf("[WS] Client %d closed connection\n", i);
            continue;
        }
        if (opcode == WS_OPCODE_PING) {
            ws_send_frame(fd, WS_OPCODE_PONG, payload, payload_len);
            continue;
        }
        if (opcode == WS_OPCODE_PONG) continue;

        // Text or binary from client — copy to receive buffer
        if (payload_len > 0 && payload_len < WS_BUF_SIZE) {
            memcpy(ws->recv_buf, payload, payload_len);
            ws->recv_buf[payload_len] = 0;
            ws->last_client_index = i;
            return payload_len;
        }
    }

    return 0;
}

void ws_cleanup(WSServer *ws) {
    for (int i = 0; i < WS_MAX_CLIENTS; i++) {
        if (ws->clients[i].active) {
            close(ws->clients[i].fd);
            ws->clients[i].active = 0;
        }
    }
    if (ws->listen_fd > 0) close(ws->listen_fd);
    printf("[WS] Server cleaned up\n");
}
