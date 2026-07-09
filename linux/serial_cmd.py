#!/usr/bin/env python3
"""Send a command over serial and print output."""
import sys, time, serial, argparse

def run_cmd(port, baud, cmd, wait=3):
    ser = serial.Serial(port, baud, timeout=0.1)
    time.sleep(0.5)
    # Drain any pending data
    while ser.read(1024):
        pass
    # Send command
    ser.write((cmd + '\n').encode())
    time.sleep(wait)
    out = b''
    while True:
        chunk = ser.read(4096)
        if not chunk:
            break
        out += chunk
    ser.close()
    return out.decode('utf-8', errors='replace')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cmd', nargs='+')
    parser.add_argument('--port', default='COM11')
    parser.add_argument('--baud', type=int, default=115200)
    parser.add_argument('--wait', type=float, default=5)
    args = parser.parse_args()
    cmd = ' '.join(args.cmd)
    print(f"$ {cmd}")
    print(run_cmd(args.port, args.baud, cmd, args.wait))
