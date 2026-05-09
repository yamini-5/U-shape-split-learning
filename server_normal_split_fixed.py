# server_normal_split_fixed.py
# Fixed normal split learning server
# Changes:
# 1) Fixed seed.
# 2) Same architecture as fixed U-shape: no dropout.
# 3) Sends real server-computed training accuracy to clients.
# 4) Saves server model to server_model1.pth.

import socket
import pickle
import struct
import time
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

NUM_CLIENTS = 3
PORT = 8888
EPOCHS = 3
SOCKET_TIMEOUT = 120
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ServerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(128, 64)
        self.fc2 = nn.Linear(64, 1)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.conv(x))
        x = self.gap(x).squeeze(-1)
        x = self.relu(self.fc1(x))
        x = self.sig(self.fc2(x))
        return x


# ============================================================
# SOCKET HELPERS
# ============================================================
def send_msg(sock, data):
    msg = pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack(">I", len(msg)) + msg)


def recv_msg(sock):
    raw_len = recvall(sock, 4)
    if not raw_len:
        return None
    msg_len = struct.unpack(">I", raw_len)[0]
    data = recvall(sock, msg_len)
    if data is None:
        return None
    return pickle.loads(data)


def recvall(sock, n):
    data = b""
    while len(data) < n:
        try:
            packet = sock.recv(n - len(data))
        except socket.timeout:
            raise RuntimeError(f"[Server] Socket timed out waiting for {n - len(data)} more bytes")
        if not packet:
            return None
        data += packet
    return data


# ============================================================
# HELPERS
# ============================================================
def auto_batch_size(min_samples):
    if min_samples < 100:
        return 8
    if min_samples < 500:
        return 16
    if min_samples < 2000:
        return 32
    if min_samples < 5000:
        return 64
    return 128


# ============================================================
# SERVER MAIN
# ============================================================
def run_server():
    set_seed(SEED)
    start_time = time.time()

    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind(("0.0.0.0", PORT))
    server_socket.listen(NUM_CLIENTS)
    print(f"[Server] Fixed normal split server listening on port {PORT}; waiting for {NUM_CLIENTS} clients")

    client_sockets = {}
    counts = {}
    for _ in range(NUM_CLIENTS):
        conn, addr = server_socket.accept()
        conn.settimeout(SOCKET_TIMEOUT)
        msg = recv_msg(conn)
        if msg is None:
            raise RuntimeError("[Server] Empty handshake")
        cid = msg["id"]
        count = msg["count"]
        client_sockets[cid] = conn
        counts[cid] = count
        print(f"[Server] Connected {cid} @ {addr} | samples={count}")

    min_samples = min(counts.values())
    batch_size = auto_batch_size(min_samples)
    num_batches = min_samples // batch_size
    effective = num_batches * batch_size
    if num_batches == 0:
        raise RuntimeError(f"[Server] Not enough samples: min_samples={min_samples}, batch_size={batch_size}")

    cfg = {
        "num_batches": num_batches,
        "batch_size": batch_size,
        "effective_samples": effective,
        "epochs": EPOCHS,
    }
    print(f"[Server] batch_size={batch_size}, effective={effective}, batches={num_batches}")

    for conn in client_sockets.values():
        send_msg(conn, cfg)

    model = ServerModel()
    opt = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.BCELoss()
    client_order = sorted(client_sockets.keys())

    for epoch in range(EPOCHS):
        epoch_start = time.time()
        epoch_losses = []
        epoch_correct = 0
        epoch_total = 0
        model.train()
        print(f"\n[Server] === Epoch {epoch+1}/{EPOCHS} ===")

        pbar = tqdm(range(num_batches), desc=f"[Server] Epoch {epoch+1}/{EPOCHS}")

        for _ in pbar:
            batch_acts = []
            batch_labels = []
            client_sizes = []

            for cid in client_order:
                msg = recv_msg(client_sockets[cid])
                if msg is None:
                    raise RuntimeError(f"[Server] {cid} disconnected during activation step")
                batch_acts.append(msg["activation"])
                batch_labels.append(msg["labels"])
                client_sizes.append(len(msg["labels"]))

            combined_acts = np.concatenate(batch_acts, axis=0)
            combined_labels = np.concatenate(batch_labels, axis=0)

            act_tensor = torch.tensor(combined_acts, dtype=torch.float32, requires_grad=True)
            y_tensor = torch.tensor(combined_labels, dtype=torch.float32)

            opt.zero_grad()
            pred = model(act_tensor)
            loss = loss_fn(pred, y_tensor)
            loss.backward()
            opt.step()

            batch_loss = float(loss.item())
            pred_binary = (pred.detach().cpu().numpy() > 0.5).astype(np.float32)
            correct_all = (pred_binary == combined_labels).astype(np.int32).reshape(-1)

            epoch_losses.append(batch_loss)
            epoch_correct += int(correct_all.sum())
            epoch_total += len(combined_labels)

            upstream_np = act_tensor.grad.detach().cpu().numpy()
            split_upstreams = np.split(upstream_np, NUM_CLIENTS, axis=0)
            split_corrects = []
            start = 0
            for size in client_sizes:
                end = start + size
                split_corrects.append(int(correct_all[start:end].sum()))
                start = end

            for i, cid in enumerate(client_order):
                send_msg(client_sockets[cid], {
                    "upstream_grad": split_upstreams[i],
                    "loss": batch_loss,
                    "batch_correct": split_corrects[i],
                    "batch_total": client_sizes[i],
                })

            pbar.set_postfix(loss=f"{batch_loss:.4f}", acc=f"{correct_all.mean():.3f}")

        for cid in client_order:
            msg = recv_msg(client_sockets[cid])
            if msg is None or not msg.get("epoch_done"):
                raise RuntimeError(f"[Server] {cid} did not send epoch_done")

        train_acc = epoch_correct / epoch_total if epoch_total else 0.0
        print(f"[Server] Epoch {epoch+1} complete | Avg Loss={np.mean(epoch_losses):.4f} | Train Acc={train_acc:.4f} | Time={time.time()-epoch_start:.2f}s")

    torch.save(model.state_dict(), "server_model1.pth")
    print("[Server] Server model saved to server_model1.pth")

    for conn in client_sockets.values():
        conn.close()
    server_socket.close()
    print(f"[Server] Shutdown complete | Total time={time.time()-start_time:.2f}s")


if __name__ == "__main__":
    run_server()
