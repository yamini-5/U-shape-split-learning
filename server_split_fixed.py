import socket
import pickle
import struct
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import time

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

NUM_CLIENTS = 3
PORT = 8888
EPOCHS = 10
LR = 5e-4
SOCKET_TIMEOUT = 120


class MiddleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm1d(128)
        self.relu = nn.ReLU()
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, 64)
        self.bn_fc = nn.BatchNorm1d(64)

    def forward(self, x):
        x = self.relu(self.bn(self.conv(x)))
        x = self.gap(x).squeeze(-1)
        x = self.relu(self.bn_fc(self.fc(x)))
        return x


def send_msg(sock, data):
    msg = pickle.dumps(data)
    sock.sendall(struct.pack(">I", len(msg)) + msg)


def recvall(sock, n):
    data = b""
    while len(data) < n:
        packet = sock.recv(n - len(data))
        if not packet:
            return None
        data += packet
    return data


def recv_msg(sock):
    raw_len = recvall(sock, 4)
    if not raw_len:
        return None
    msg_len = struct.unpack(">I", raw_len)[0]
    data = recvall(sock, msg_len)
    if data is None:
        return None
    return pickle.loads(data)


def auto_batch_size(min_samples):
    if min_samples < 100:
        return 8
    elif min_samples < 500:
        return 16
    elif min_samples < 2000:
        return 32
    elif min_samples < 5000:
        return 64
    else:
        return 128


def run_server():
    start_time = time.time()

    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind(("0.0.0.0", PORT))
    server_socket.listen(NUM_CLIENTS)

    print(f"[U-Shape Server] Waiting for {NUM_CLIENTS} clients...")

    client_sockets = {}
    counts = {}

    for _ in range(NUM_CLIENTS):
        conn, addr = server_socket.accept()
        conn.settimeout(SOCKET_TIMEOUT)

        msg = recv_msg(conn)
        cid = msg["id"]
        count = msg["count"]

        client_sockets[cid] = conn
        counts[cid] = count

        print(f"[U-Shape Server] Connected {cid} | samples={count}")

    min_samples = min(counts.values())
    batch_size = auto_batch_size(min_samples)
    num_batches = min_samples // batch_size
    effective_samples = num_batches * batch_size

    cfg = {
        "batch_size": batch_size,
        "num_batches": num_batches,
        "effective_samples": effective_samples,
        "epochs": EPOCHS,
    }

    for conn in client_sockets.values():
        send_msg(conn, cfg)

    middle = MiddleModel()
    opt_middle = optim.Adam(middle.parameters(), lr=LR)

    client_order = sorted(client_sockets.keys())

    for epoch in range(EPOCHS):
        print(f"\n[U-Shape Server] Epoch {epoch + 1}/{EPOCHS}")
        middle.train()
        losses = []

        for _ in tqdm(range(num_batches)):
            batch_acts = []

            for cid in client_order:
                msg = recv_msg(client_sockets[cid])
                batch_acts.append(msg["activation"])

            combined_acts = np.concatenate(batch_acts, axis=0)
            act_tensor = torch.tensor(
                combined_acts, dtype=torch.float32, requires_grad=True
            )

            opt_middle.zero_grad()

            server_out = middle(act_tensor)
            server_out_np = server_out.detach().cpu().numpy()

            split_outs = np.split(server_out_np, NUM_CLIENTS, axis=0)

            for i, cid in enumerate(client_order):
                send_msg(client_sockets[cid], {"server_out": split_outs[i]})

            batch_grads = []

            for cid in client_order:
                msg = recv_msg(client_sockets[cid])
                batch_grads.append(msg["tail_grad"])
                losses.append(msg["loss"])

            stacked_grads = torch.tensor(
                np.concatenate(batch_grads, axis=0), dtype=torch.float32
            ) / NUM_CLIENTS

            server_out.backward(stacked_grads)
            opt_middle.step()

            upstream_np = act_tensor.grad.detach().cpu().numpy()
            split_upstreams = np.split(upstream_np, NUM_CLIENTS, axis=0)

            for i, cid in enumerate(client_order):
                send_msg(client_sockets[cid], {"upstream_grad": split_upstreams[i]})

        for cid in client_order:
            recv_msg(client_sockets[cid])

        print(
            f"[U-Shape Server] Epoch {epoch + 1} complete | "
            f"Avg Loss: {np.mean(losses):.4f}"
        )

    torch.save(middle.state_dict(), "middle_model.pth")
    print("[U-Shape Server] Saved middle_model.pth")

    for conn in client_sockets.values():
        conn.close()

    server_socket.close()

    print(f"[U-Shape Server] Done | Time: {time.time() - start_time:.2f}s")


if __name__ == "__main__":
    run_server()