#ifndef WS_SERVER_H
#define WS_SERVER_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* WebSocket opcodes */
#define WS_OPCODE_CONTINUE   0x0
#define WS_OPCODE_TEXT       0x1
#define WS_OPCODE_BINARY     0x2
#define WS_OPCODE_CLOSE      0x8
#define WS_OPCODE_PING       0x9
#define WS_OPCODE_PONG       0xA

#define WS_MAX_CLIENTS 4
#define WS_BUF_SIZE    65536  /* 64KB recv buffer */
#define WS_SEND_BUF    262144 /* 256KB send buffer for JPEG frames */

typedef struct {
    int fd;
    int active;
    int handshaken;  /* 0 = waiting for HTTP upgrade, 1 = WebSocket ready */
    int state_only;  /* 1 = receive state JSON only, no binary video frames */
} WSClient;

typedef struct {
    int listen_fd;
    int port;
    int last_client_index;
    WSClient clients[WS_MAX_CLIENTS];
    uint8_t recv_buf[WS_BUF_SIZE];
    uint8_t send_buf[WS_SEND_BUF];
    int send_len;
} WSServer;

/* Initialize WebSocket server on given port.
 * Returns 0 on success, -1 on failure. */
int ws_init(WSServer *ws, int port);

/* Poll for new connections and incoming data.
 * Should be called periodically from main loop.
 * Returns:
 *   0 = nothing new
 *  >0 = number of bytes read from a client (data in ws->recv_buf)
 *  -1 = error
 */
int ws_poll(WSServer *ws);

/* Send a text frame to all connected clients. */
int ws_broadcast_text(WSServer *ws, const char *text, int len);

/* Send a binary frame to all connected clients. */
int ws_broadcast_binary(WSServer *ws, const uint8_t *data, int len);

/* Cleanup and close all connections. */
void ws_cleanup(WSServer *ws);

/* Parse a received WebSocket frame.
 * Extracts the payload and opcode from the receive buffer.
 * Returns payload length, or 0 for control frames, or -1 on error. */
int ws_parse_frame(const uint8_t *buf, int len, uint8_t *opcode_out,
                   uint8_t *payload_out, int *payload_len_out);

#ifdef __cplusplus
}
#endif

#endif /* WS_SERVER_H */
