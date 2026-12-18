#!/usr/bin/env python3
"""Record the Go2 head camera without decoding it (runs on the NX, standard library only, Python 3.8).

The Go2 main board multicasts RTP/H264 on 230.1.1.1:1720 (1280x720, ~14.3 fps). This joins the group next to any other
reader, unpacks the RTP packets and writes
    cam.h264          the raw H264 byte stream (Annex B), starting at a key frame
    cam_frames.csv    idx, recv_ns (NX clock, kernel time of the frame's first packet), rtp (camera 90 kHz clock, unwrapped),
                      offset, size (bytes in cam.h264), key, lost (packets missing in or right before this frame)
Both clocks are kept: recv_ns is on the clock of the LiDAR / IMU / odometry stamps but jitters with the network, rtp does not
jitter but has its own zero. gs_io.frame_times() joins them.

    python3 rec_cam.py <out_dir> [--iface eth0] [--seconds 60]        # Ctrl+C / SIGTERM = clean stop
"""
import argparse
import os
import signal
import socket
import struct
import subprocess
import time

GROUP, PORT = "230.1.1.1", 1720
SO_TIMESTAMPNS = 35
START = b"\x00\x00\x00\x01"


def iface_ip(iface=None):
    """IPv4 address of the interface on the robot LAN (or of the named one)."""
    out = subprocess.run(["ip", "-4", "-o", "addr"], stdout=subprocess.PIPE, universal_newlines=True).stdout
    for line in out.splitlines():
        w = line.split()
        if (iface and w[1] == iface) or (not iface and w[3].startswith("192.168.123.")):
            return w[3].split("/")[0]
    raise SystemExit("no interface %s (is the robot LAN cable in?)" % (iface or "on 192.168.123.x"))


class Depay:
    """RTP packets -> H264 access units (frames). push() returns a finished frame dict or None."""

    def __init__(self):
        self.seq = self.ts = None
        self.wrap = 0                  # unwraps the 32-bit RTP time
        self.nals, self.fu, self.t0, self.lost = [], None, 0, 0
        self.sps = self.pps = None

    def _finish(self):
        nals, self.nals, self.fu = self.nals, [], None
        lost, self.lost = self.lost, 0
        if not any(n[0] & 31 in (1, 5) for n in nals):
            self.lost = lost           # only parameter sets so far: keep the loss count for the picture that follows
            return None
        key = any(n[0] & 31 == 5 for n in nals)
        if key and self.sps and self.pps and not any(n[0] & 31 == 7 for n in nals):
            nals = [self.sps, self.pps] + nals
        return dict(recv_ns=self.t0, rtp=self.wrap + self.ts, key=int(key), lost=lost,
                    data=b"".join(START + n for n in nals))

    def _nal(self, n):
        if not n:
            return
        k = n[0] & 31
        if k == 7:
            self.sps = n
        elif k == 8:
            self.pps = n
        self.nals.append(n)

    def push(self, pkt, recv_ns):
        if len(pkt) < 13 or pkt[0] >> 6 != 2:
            return None
        b0, b1, seq, ts = struct.unpack("!BBHI", pkt[:8])
        head = 12 + 4 * (b0 & 15)
        if b0 & 16:
            head += 4 + 4 * struct.unpack("!H", pkt[head + 2:head + 4])[0]
        p = pkt[head:len(pkt) - (pkt[-1] if b0 & 32 else 0)]
        if not p:
            return None
        gap = 0 if self.seq is None else (seq - self.seq - 1) & 0xFFFF
        if gap > 0x8000:                # late or repeated packet: drop it
            return None
        self.seq = seq
        done = None
        if self.ts is not None and ts != self.ts:
            if self.nals:
                done = self._finish()   # the marker packet was lost
            if ts < self.ts and self.ts - ts > 1 << 31:
                self.wrap += 1 << 32
        if not self.nals and self.fu is None:
            self.t0 = recv_ns
        self.ts = ts
        if gap:
            self.lost += gap
            self.fu = None
        k = p[0] & 31
        if 1 <= k <= 23:
            self._nal(p)
        elif k == 24:                   # STAP-A: several small units in one packet
            i = 1
            while i + 2 <= len(p):
                n = struct.unpack("!H", p[i:i + 2])[0]
                self._nal(p[i + 2:i + 2 + n])
                i += 2 + n
        elif k == 28 and len(p) > 2:    # FU-A: one unit over several packets
            if p[1] & 128:
                self.fu = [bytes([(p[0] & 0xE0) | (p[1] & 31)]), p[2:]]
            elif self.fu is not None:
                self.fu.append(p[2:])
            if p[1] & 64 and self.fu is not None:
                self._nal(b"".join(self.fu))
                self.fu = None
        if b1 & 128:                    # marker = last packet of the frame
            done = self._finish() or done
        return done


def open_socket(ip):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)          # share the port with the panel / cv readers
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
    s.setsockopt(socket.SOL_SOCKET, SO_TIMESTAMPNS, 1)
    s.bind((GROUP, PORT))
    s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, socket.inet_aton(GROUP) + socket.inet_aton(ip))
    s.settimeout(0.5)
    return s


def recv(s):
    pkt, anc, _, _ = s.recvmsg(65536, 64)
    for level, kind, data in anc:
        if level == socket.SOL_SOCKET and kind == SO_TIMESTAMPNS:
            sec, ns = struct.unpack("qq", data[:16])
            return pkt, sec * 1000000000 + ns
    return pkt, time.time_ns()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--iface")
    ap.add_argument("--seconds", type=float, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.append(1))
    s, d = open_socket(iface_ip(a.iface)), Depay()
    idx = off = lost = 0
    t_start = t_flush = t_pkt = time.time()
    with open(os.path.join(a.out, "cam.h264"), "wb") as fv, open(os.path.join(a.out, "cam_frames.csv"), "w") as fc:
        fc.write("idx,recv_ns,rtp,offset,size,key,lost\n")
        while not stop and not (a.seconds and time.time() - t_start > a.seconds):
            now = time.time()
            if now - t_flush > 1.0:
                fv.flush(), fc.flush()
                t_flush = now
            try:
                pkt, t = recv(s)
            except socket.timeout:
                if now - t_pkt > 5:
                    print("no camera packets for 5 s", flush=True)
                    t_pkt = now
                continue
            t_pkt = now
            f = d.push(pkt, t)
            if f is None or (idx == 0 and not f["key"]):
                continue
            if idx:
                lost += f["lost"]
            fv.write(f["data"])
            fc.write("%d,%d,%d,%d,%d,%d,%d\n" % (idx, f["recv_ns"], f["rtp"], off, len(f["data"]), f["key"],
                                                 f["lost"] if idx else 0))
            off += len(f["data"])
            idx += 1
    dt = time.time() - t_start
    print("camera: %d frames in %.1f s (%.1f fps), %.1f MB, %d packets lost" % (idx, dt, idx / max(dt, 1e-6), off / 1e6, lost))


if __name__ == "__main__":
    main()
