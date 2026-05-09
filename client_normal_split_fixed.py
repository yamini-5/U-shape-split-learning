# client_normal_split_fixed.py
# Fixed normal split learning client
# Changes:
# 1) Fixed seeds.
# 2) Removes fake training accuracy from activation mean.
# 3) Receives real batch accuracy from server.
# 4) Saves client front weights.
# 5) Evaluation uses saved shared server model.

import os
import sys
import json
import time
import socket
import pickle
import struct
import random

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import f1_score, confusion_matrix

SERVER_IP = "127.0.0.1"
SERVER_PORT = 8888
SOCKET_TIMEOUT = 120
SEED = 42

SENT_BYTES = 0
RECV_BYTES = 0


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# SOCKET HELPERS
# ============================================================
def send_msg(sock, data):
    global SENT_BYTES
    msg = pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)
    packet = struct.pack(">I", len(msg)) + msg
    sock.sendall(packet)
    SENT_BYTES += len(packet)


def recv_msg(sock):
    global RECV_BYTES
    raw_len = recvall(sock, 4)
    if not raw_len:
        return None
    msg_len = struct.unpack(">I", raw_len)[0]
    data = recvall(sock, msg_len)
    if data is None:
        return None
    RECV_BYTES += 4 + msg_len
    return pickle.loads(data)


def recvall(sock, n):
    data = b""
    while len(data) < n:
        try:
            packet = sock.recv(n - len(data))
        except socket.timeout:
            raise RuntimeError(f"[Client] Socket timed out waiting for {n - len(data)} more bytes")
        if not packet:
            return None
        data += packet
    return data


# ============================================================
# SAVE RESULTS
# ============================================================
def save_results(method, machine_id, acc, f1, time_taken, sent_mb, recv_mb):
    os.makedirs("logs", exist_ok=True)
    result = {
        "method": method,
        "client": machine_id,
        "accuracy": float(acc),
        "f1": float(f1),
        "time": float(time_taken),
        "sent_MB": float(sent_mb),
        "recv_MB": float(recv_mb),
        "total_comm_MB": float(sent_mb + recv_mb),
    }
    path = f"logs/{method}_{machine_id}.json"
    with open(path, "w") as f:
        json.dump(result, f, indent=4)
    print(f"[{machine_id}] Results saved to {path}")


# ============================================================
# MODELS
# ============================================================
class FrontModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(3, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.pool = nn.MaxPool1d(2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        return x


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
# DATA
# ============================================================
def load_data(machine_id, base_dir="new_train"):
    X, y = [], []
    for folder, label in [("good", 0), ("bad", 1)]:
        path = os.path.join(base_dir, machine_id, folder)
        if not os.path.exists(path):
            print(f"[{machine_id}] Warning: path not found: {path}")
            continue
        files = sorted(f for f in os.listdir(path) if f.endswith(".h5"))
        for f in tqdm(files, desc=f"Loading {machine_id}/{folder}"):
            with h5py.File(os.path.join(path, f), "r") as hf:
                X.append(hf["vibration_data"][:])
                y.append(label)
    if not X:
        raise RuntimeError(f"[{machine_id}] No training data found in {base_dir}/{machine_id}")
    X = np.stack(X).astype(np.float32)
    y = np.array(y, dtype=np.float32)
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]


def load_global_test(base_dir="new_test"):
    X, y = [], []
    for folder, label in [("good", 0), ("bad", 1)]:
        path = os.path.join(base_dir, folder)
        if not os.path.exists(path):
            print(f"Warning: test path not found: {path}")
            continue
        files = sorted(f for f in os.listdir(path) if f.endswith(".h5"))
        for f in tqdm(files, desc=f"Loading test/{folder}"):
            with h5py.File(os.path.join(path, f), "r") as hf:
                X.append(hf["vibration_data"][:])
                y.append(label)
    if not X:
        raise RuntimeError(f"No test data found in {base_dir}")
    X = np.stack(X).astype(np.float32)
    y = np.array(y, dtype=np.float32)
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]


# ============================================================
# CLIENT MAIN
# ============================================================
def run_client():
    global SENT_BYTES, RECV_BYTES
    set_seed(SEED)
    SENT_BYTES = 0
    RECV_BYTES = 0
    start_time = time.time()

    if len(sys.argv) < 2:
        print("Usage: python client_normal_split_fixed.py <M01|M02|M03>")
        sys.exit(1)

    machine_id = sys.argv[1]
    print(f"[{machine_id}] Starting fixed normal split client...")

    X_train, y_train = load_data(machine_id, "new_train")
    print(f"[{machine_id}] Loaded {len(X_train)} training samples")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(SOCKET_TIMEOUT)
    try:
        sock.connect((SERVER_IP, SERVER_PORT))
    except (ConnectionRefusedError, socket.timeout) as e:
        print(f"[{machine_id}] Could not connect to server {SERVER_IP}:{SERVER_PORT} — {e}")
        sys.exit(1)

    send_msg(sock, {"id": machine_id, "count": len(X_train)})

    cfg = recv_msg(sock)
    if cfg is None:
        raise RuntimeError(f"[{machine_id}] Did not receive config from server")

    num_batches = cfg["num_batches"]
    batch_size = cfg["batch_size"]
    effective = cfg["effective_samples"]
    epochs = cfg["epochs"]
    print(f"[{machine_id}] batch_size={batch_size}, batches={num_batches}, effective={effective}, epochs={epochs}")

    X_tr = X_train[:effective]
    y_tr = y_train[:effective]

    front = FrontModel()
    opt_front = optim.Adam(front.parameters(), lr=0.001)

    for epoch in range(epochs):
        idx = np.random.permutation(effective)
        X_ep = X_tr[idx]
        y_ep = y_tr[idx]

        front.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0

        pbar = tqdm(range(num_batches), desc=f"[{machine_id}] Epoch {epoch+1}/{epochs}")

        for b in pbar:
            s = b * batch_size
            e = s + batch_size

            x_batch = torch.tensor(X_ep[s:e].transpose(0, 2, 1), dtype=torch.float32)
            y_batch = y_ep[s:e].reshape(-1, 1)

            opt_front.zero_grad()
            act = front(x_batch)

            send_msg(sock, {
                "activation": act.detach().cpu().numpy(),
                "labels": y_batch,
            })

            msg = recv_msg(sock)
            if msg is None:
                raise RuntimeError(f"[{machine_id}] Server disconnected during batch {b}")

            upstream = torch.tensor(msg["upstream_grad"], dtype=torch.float32)
            batch_loss = float(msg["loss"])
            batch_correct = int(msg.get("batch_correct", 0))
            batch_total = int(msg.get("batch_total", len(y_batch)))

            act.backward(upstream)
            opt_front.step()

            epoch_loss += batch_loss
            epoch_correct += batch_correct
            epoch_total += batch_total
            pbar.set_postfix(loss=f"{batch_loss:.4f}", acc=f"{batch_correct / max(1, batch_total):.3f}")

        send_msg(sock, {"epoch_done": True})
        avg_loss = epoch_loss / num_batches
        train_acc = epoch_correct / epoch_total if epoch_total else 0.0
        print(f"[{machine_id}] Epoch {epoch+1} done | Avg Loss={avg_loss:.4f} | Server Train Acc={train_acc:.4f}")

    sock.close()
    print(f"[{machine_id}] Training complete")

    os.makedirs("models", exist_ok=True)
    torch.save(front.state_dict(), f"models/normal_front_{machine_id}.pth")

    server_weights = "server_model1.pth"
    if not os.path.exists(server_weights):
        print(f"[{machine_id}] Warning: {server_weights} not found. Skipping evaluation")
        return

    X_test, y_test = load_global_test("new_test")
    server_model = ServerModel()
    server_model.load_state_dict(torch.load(server_weights, map_location="cpu", weights_only=True))
    server_model.eval()
    front.eval()

    all_preds = []
    with torch.no_grad():
        for s in range(0, len(X_test), batch_size):
            e = min(s + batch_size, len(X_test))
            x_t = torch.tensor(X_test[s:e].transpose(0, 2, 1), dtype=torch.float32)
            p = server_model(front(x_t))
            all_preds.extend(p.squeeze(1).cpu().numpy().tolist())

    preds_np = np.array(all_preds)
    preds_bin = (preds_np > 0.5).astype(int)
    y_true = y_test[:len(preds_bin)].astype(int)

    acc = float((preds_bin == y_true).mean())
    f1 = float(f1_score(y_true, preds_bin, zero_division=0))
    cm = confusion_matrix(y_true, preds_bin)

    print(f"[{machine_id}] Test Accuracy: {acc:.4f}")
    print(f"[{machine_id}] Test F1 Score: {f1:.4f}")
    print(f"[{machine_id}] Confusion Matrix:\n{cm}")

    sent_mb = SENT_BYTES / (1024 * 1024)
    recv_mb = RECV_BYTES / (1024 * 1024)
    print(f"[{machine_id}] Sent={sent_mb:.2f} MB | Received={recv_mb:.2f} MB")

    save_results("normal_split", machine_id, acc, f1, time.time() - start_time, sent_mb, recv_mb)


if __name__ == "__main__":
    run_client()
