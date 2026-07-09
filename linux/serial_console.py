#!/usr/bin/env python3
"""Simple serial console for debugging the board."""
import sys, time, threading, serial

PORT = 'COM11'
BAUD = 115200

def read_thread(ser):
    while True:
        try:
            data = ser.read(1)
            if data:
                sys.stdout.buffer.write(data)
                sys.stdout.flush()
        except:
            break

def main():
    ser = serial.Serial(PORT, BAUD, timeout=0.05)
    print(f"Connected to {PORT} at {BAUD}", flush=True)
    t = threading.Thread(target=read_thread, args=(ser,), daemon=True)
    t.start()
    try:
        while True:
            cmd = input()
            if cmd.strip() == 'exit':
                break
            ser.write((cmd + '\n').encode())
    except (EOFError, KeyboardInterrupt):
        pass
    ser.close()

if __name__ == '__main__':
    main()
