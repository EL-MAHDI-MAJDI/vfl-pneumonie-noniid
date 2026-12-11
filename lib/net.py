import pickle, struct
import torch

def send(sock, obj):
    b = pickle.dumps(obj, protocol=4)
    sock.sendall(struct.pack("!Q", len(b)) + b)

def _recvall(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ConnectionError("connexion fermee")
        buf.extend(chunk)
    return bytes(buf)

def recv(sock):
    n = struct.unpack("!Q", _recvall(sock, 8))[0]
    return pickle.loads(_recvall(sock, n))

def get_np(m):
    return [p.detach().cpu().numpy().copy() for p in m.parameters()]

def set_np(m, w):
    with torch.no_grad():
        for p, t in zip(m.parameters(), w):
            p.copy_(torch.as_tensor(t, device=p.device))