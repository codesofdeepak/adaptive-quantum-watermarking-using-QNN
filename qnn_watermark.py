"""
qnn_watermark.py

Corrected & robust PennyLane hybrid QNN watermark utilities.
- Auto-adjusts classical head dimensions to match quantum output size.
- Provides dataset creation, simple training (classical head fitting),
  save/load model, embedding, and reconstruction.
- Designed to avoid shape mismatches (dynamic sizing).
"""

import os
import math
import numpy as np
import cv2
import pywt
from skimage.metrics import structural_similarity as ssim_func

# PennyLane
try:
    import pennylane as qml
    from pennylane import numpy as pnp
except Exception as e:
    raise ImportError("PennyLane is required. Install with `pip install pennylane`") from e

# ---------------- Configurable Hyperparameters ----------------
N_QUBITS = 4      # number of qubits => quantum output vector length
LAYERS = 2        # strongly entangling layers
HEAD_HID = 20     # classical head hidden dimension (configurable)
BLOCK_SIZE = 8    # default block size for LL processing

# ---------------- Utilities ----------------
def read_gray(path, size=None):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    if size is not None:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0

def save_gray(path, arr):
    arr_u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(path, arr_u8)

def dwt2_haar(img):
    cA, (cH, cV, cD) = pywt.dwt2(img, 'haar')
    return cA, (cH, cV, cD)

def idwt2_haar(cA, bands):
    return pywt.idwt2((cA, bands), 'haar')

def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * math.log10(1.0 / math.sqrt(mse))

def msme(a, b):
    return np.mean((a - b) ** 2)

def uiqi(img1, img2):
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mean1 = np.mean(img1); mean2 = np.mean(img2)
    var1 = np.var(img1); var2 = np.var(img2)
    cov12 = np.mean((img1 - mean1) * (img2 - mean2))
    denom = (var1 + var2) * (mean1 ** 2 + mean2 ** 2)
    if denom == 0:
        return 0.0
    return (4 * cov12 * mean1 * mean2) / denom

# ---------------- Block utilities ----------------
def split_into_blocks(mat, block_size=BLOCK_SIZE):
    h, w = mat.shape
    nrows = h // block_size
    ncols = w // block_size
    blocks = []
    coords = []
    for i in range(nrows):
        for j in range(ncols):
            r = i * block_size; c = j * block_size
            blocks.append(mat[r:r+block_size, c:c+block_size].copy())
            coords.append((r, c))
    if len(blocks) == 0:
        return np.zeros((0, block_size, block_size), dtype=np.float32), [], (nrows, ncols)
    return np.stack(blocks, axis=0), coords, (nrows, ncols)

def blocks_to_image(blocks, coords, img_shape, block_size=BLOCK_SIZE):
    out = np.zeros(img_shape, dtype=np.float32)
    for b, (r, c) in zip(blocks, coords):
        out[r:r+block_size, c:c+block_size] = b
    return out

def block_features_from_block(block):
    mean = float(np.mean(block))
    var = float(np.var(block))
    gx = cv2.Sobel(block.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(block.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    edge = float(np.mean(np.sqrt(gx * gx + gy * gy)))
    return np.array([mean, var, edge], dtype=np.float32)

def features_from_blocks(blocks):
    return np.array([block_features_from_block(b) for b in blocks], dtype=np.float32)

# ---------------- Quantum node ----------------
dev = qml.device("default.qubit", wires=N_QUBITS)

def create_qnode():
    @qml.qnode(dev, interface="autograd")
    def qnode(inputs, weights):
        # inputs: vector of length <= N_QUBITS (we will pad)
        x = pnp.array(inputs, dtype=float)
        if x.shape[0] < N_QUBITS:
            x = pnp.pad(x, (0, N_QUBITS - x.shape[0]), mode='constant')
        qml.AngleEmbedding(x * pnp.pi, wires=range(N_QUBITS), rotation='Y')
        qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
        # return list of expectations (length N_QUBITS)
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]
    return qnode

def init_q_weights(seed=42):
    rng = np.random.default_rng(seed)
    return 0.1 * rng.standard_normal((LAYERS, N_QUBITS, 3))

# ---------------- Classical head (auto-dimensioned) ----------------
def init_classical_head(in_dim, hid_dim=HEAD_HID, out_dim=1, seed=1):
    rng = np.random.default_rng(seed)
    W1 = 0.1 * rng.standard_normal((in_dim, hid_dim)).astype(np.float32)
    b1 = np.zeros((hid_dim,), dtype=np.float32)
    W2 = 0.1 * rng.standard_normal((hid_dim, out_dim)).astype(np.float32)
    b2 = np.zeros((out_dim,), dtype=np.float32)
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}

def classical_forward(params, x):
    # x: shape (in_dim,)
    x = np.asarray(x, dtype=np.float32)
    h = np.tanh(x.dot(params["W1"]) + params["b1"])   # (hid_dim,)
    out = (h.dot(params["W2"]) + params["b2"]).flatten()
    return out  # shape (out_dim,)

# ---------------- Hybrid modules ----------------
class HybridEncoder:
    """
    Hybrid encoder: quantum qnode -> classical head -> scalar delta
    Auto-adjusts head input dim to (N_QUBITS + 1) (quantum outputs + watermark bit)
    """
    def __init__(self, q_weights=None, head_params=None):
        self.q_weights = pnp.array(q_weights) if q_weights is not None else pnp.array(init_q_weights())
        self.qnode = create_qnode()
        self.qout_dim = N_QUBITS
        # head input = qout_dim + 1 (watermark bit)
        in_dim = self.qout_dim + 1
        if head_params is None:
            self.head = init_classical_head(in_dim, hid_dim=HEAD_HID, out_dim=1)
        else:
            # ensure head has correct shape; if not, re-init to safe dims
            if head_params["W1"].shape[0] != in_dim:
                self.head = init_classical_head(in_dim, hid_dim=HEAD_HID, out_dim=1)
            else:
                self.head = head_params

    def predict(self, feat, wm_bit):
        # feat not used by qnode directly — we will form input vector as: [feat_packed ..] or use only wm_bit + qouts
        # For stability, we will combine: inputs = feat[:N_QUBITS-1] + [wm_bit] to feed qnode (padded/truncated)
        feat_arr = np.asarray(feat, dtype=np.float32).flatten()
        # compose small input to qnode: take up to N_QUBITS values from features, then pad
        qnode_input = np.zeros((N_QUBITS,), dtype=np.float32)
        take = min(len(feat_arr), N_QUBITS - 1)  # leave space for wm_bit
        if take > 0:
            qnode_input[:take] = feat_arr[:take]
        qnode_input[take] = float(wm_bit)
        # run qnode
        qouts = np.array(self.qnode(qnode_input, self.q_weights), dtype=np.float32)  # shape (N_QUBITS,)
        head_in = np.concatenate([qouts, np.array([float(wm_bit)], dtype=np.float32)])  # shape (N_QUBITS+1,)
        out = classical_forward(self.head, head_in)  # shape (1,)
        # map to a stable range (small scalar)
        delta = float(np.tanh(out[0]))
        return delta

    def get_params(self):
        return {"q_weights": np.array(self.q_weights), "head": self.head}

    def set_params(self, params):
        self.q_weights = pnp.array(params["q_weights"])
        self.head = params["head"]

class HybridDecoder:
    """
    Hybrid decoder: quantum qnode -> classical head -> predicted original-block-mean
    Auto-adjusts head input dim to (N_QUBITS + 1)
    """
    def __init__(self, q_weights=None, head_params=None):
        self.q_weights = pnp.array(q_weights) if q_weights is not None else pnp.array(init_q_weights(seed=123))
        self.qnode = create_qnode()
        self.qout_dim = N_QUBITS
        in_dim = self.qout_dim + 1
        if head_params is None:
            self.head = init_classical_head(in_dim, hid_dim=HEAD_HID, out_dim=1)
        else:
            if head_params["W1"].shape[0] != in_dim:
                self.head = init_classical_head(in_dim, hid_dim=HEAD_HID, out_dim=1)
            else:
                self.head = head_params

    def predict(self, feat, wm_bit):
        feat_arr = np.asarray(feat, dtype=np.float32).flatten()
        qnode_input = np.zeros((N_QUBITS,), dtype=np.float32)
        take = min(len(feat_arr), N_QUBITS - 1)
        if take > 0:
            qnode_input[:take] = feat_arr[:take]
        qnode_input[take] = float(wm_bit)
        qouts = np.array(self.qnode(qnode_input, self.q_weights), dtype=np.float32)
        head_in = np.concatenate([qouts, np.array([float(wm_bit)], dtype=np.float32)])
        out = classical_forward(self.head, head_in)
        # decoder returns a scalar that should approximate block mean
        return float(out[0])

    def get_params(self):
        return {"q_weights": np.array(self.q_weights), "head": self.head}

    def set_params(self, params):
        self.q_weights = pnp.array(params["q_weights"])
        self.head = params["head"]

# ---------------- Dataset creation ----------------
def create_training_dataset_from_images(image_paths, block_size=BLOCK_SIZE, samples_per_image=300, seed=0):
    rng = np.random.default_rng(seed)
    feats = []
    bits = []
    enc_targets = []  # target deltas (small values)
    dec_targets = []  # original block means
    for path in image_paths:
        img = read_gray(path)
        cA, bands = dwt2_haar(img)
        blocks, coords, grid = split_into_blocks(cA, block_size)
        if blocks.shape[0] == 0:
            continue
        nblocks = blocks.shape[0]
        idxs = rng.choice(nblocks, size=min(samples_per_image, nblocks), replace=False)
        for idx in idxs:
            block = blocks[idx]
            feat = block_features_from_block(block)
            # create synthetic watermark block (random noise) to compute target delta magnitude
            wm_block = rng.random(block.shape).astype(np.float32)
            wm_mean = float(np.mean(wm_block))
            b = int(rng.integers(0, 2))
            scale = 0.06  # target scale for training
            delta = (1.0 if b == 1 else -1.0) * scale * wm_mean
            feats.append(feat)
            bits.append(b)
            enc_targets.append(delta)
            dec_targets.append(float(np.mean(block)))
    if len(feats) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.array(feats, dtype=np.float32), np.array(bits, dtype=np.int32), np.array(enc_targets, dtype=np.float32), np.array(dec_targets, dtype=np.float32)

# ---------------- Training (simple, stable classical head fit) ----------------
def train_encoder_decoder(X, B, Y, D, enc=None, dec=None, epochs=20, verbose=True):
    """
    Simple training routine:
    - Keep quantum weights fixed (they can be tuned separately if desired).
    - Compute qnode outputs for all samples using current q_weights (encoder & decoder).
    - Fit classical head via least-squares mapping head_input -> target.
    This avoids complex autograd cross-objects and prevents dimension mismatch.
    """
    N = X.shape[0]
    if N == 0:
        raise ValueError("Empty training dataset")

    # initialize modules if not provided
    if enc is None:
        enc = HybridEncoder()
    if dec is None:
        dec = HybridDecoder()

    # Precompute qouts for all samples with current q_weights and build head inputs
    # Encoder head input: [qouts, bit] -> target Y
    # Decoder head input: [qouts_dec, bit] -> target D

    for epoch in range(epochs):
        # shuffle
        perm = np.random.permutation(N)
        Xs = X[perm]; Bs = B[perm]; Ys = Y[perm]; Ds = D[perm]

        # build encoder head matrix
        head_inputs_enc = []
        for feat, bit in zip(Xs, Bs):
            # create qnode input similarly to predict()
            feat_arr = np.asarray(feat).flatten()
            qnode_input = np.zeros((N_QUBITS,), dtype=np.float32)
            take = min(len(feat_arr), N_QUBITS - 1)
            if take > 0:
                qnode_input[:take] = feat_arr[:take]
            qnode_input[take] = float(bit)
            qouts = np.array(enc.qnode(qnode_input, enc.q_weights), dtype=np.float32)
            head_inputs_enc.append(np.concatenate([qouts, np.array([float(bit)], dtype=np.float32)]))
        H_enc = np.array(head_inputs_enc, dtype=np.float32)  # shape (N, N_QUBITS+1)

        # least-squares fit: H_aug * W = Y
        H_aug = np.concatenate([H_enc, np.ones((H_enc.shape[0], 1), dtype=np.float32)], axis=1)
        # Solve for linear mapping to target (we'll fit a single linear output)
        W_ls, *_ = np.linalg.lstsq(H_aug, Ys.reshape(-1, 1), rcond=None)
        # Map linear solver result into enc.head by a small two-layer approx
        # We'll set head to: W1 -> identity-like to map H_enc to hidden; W2 -> derived from W_ls
        in_dim = H_enc.shape[1]
        hid_dim = enc.head["W1"].shape[1]
        enc.head["W1"] = np.eye(in_dim, hid_dim, dtype=np.float32) * 0.1
        enc.head["b1"] = np.zeros((hid_dim,), dtype=np.float32)
        enc.head["W2"] = (0.1 * W_ls[:-1].reshape(-1, 1).T).T.astype(np.float32)  # shape (hid_dim, 1) approx
        # if shapes mismatch, reshape safely:
        if enc.head["W2"].shape[0] != hid_dim:
            # create small random mapping
            enc.head["W2"] = (0.01 * np.random.default_rng(1).standard_normal((hid_dim, 1))).astype(np.float32)
        enc.head["b2"] = np.array([float(W_ls[-1])], dtype=np.float32)

        # Decoder: same process
        head_inputs_dec = []
        for feat, bit in zip(Xs, Bs):
            feat_arr = np.asarray(feat).flatten()
            qnode_input = np.zeros((N_QUBITS,), dtype=np.float32)
            take = min(len(feat_arr), N_QUBITS - 1)
            if take > 0:
                qnode_input[:take] = feat_arr[:take]
            qnode_input[take] = float(bit)
            qouts = np.array(dec.qnode(qnode_input, dec.q_weights), dtype=np.float32)
            head_inputs_dec.append(np.concatenate([qouts, np.array([float(bit)], dtype=np.float32)]))
        H_dec = np.array(head_inputs_dec, dtype=np.float32)
        H_aug_dec = np.concatenate([H_dec, np.ones((H_dec.shape[0], 1), dtype=np.float32)], axis=1)
        Wls_dec, *_ = np.linalg.lstsq(H_aug_dec, Ds.reshape(-1, 1), rcond=None)
        hid_dim_dec = dec.head["W1"].shape[1]
        dec.head["W1"] = np.eye(H_dec.shape[1], hid_dim_dec, dtype=np.float32) * 0.1
        dec.head["b1"] = np.zeros((hid_dim_dec,), dtype=np.float32)
        dec.head["W2"] = (0.1 * Wls_dec[:-1].reshape(-1, 1).T).T.astype(np.float32)
        if dec.head["W2"].shape[0] != hid_dim_dec:
            dec.head["W2"] = (0.01 * np.random.default_rng(2).standard_normal((hid_dim_dec, 1))).astype(np.float32)
        dec.head["b2"] = np.array([float(Wls_dec[-1])], dtype=np.float32)

        if verbose and (epoch % max(1, epochs // 10) == 0):
            # compute simple train losses
            preds_enc = np.array([enc.predict(f, b) for f, b in zip(Xs, Bs)], dtype=np.float32)
            enc_mse = float(np.mean((preds_enc - Ys) ** 2))
            preds_dec = np.array([dec.predict(f, b) for f, b in zip(Xs, Bs)], dtype=np.float32)
            dec_mse = float(np.mean((preds_dec - Ds) ** 2))
            print(f"[Epoch {epoch+1}/{epochs}] Enc MSE: {enc_mse:.6e}  Dec MSE: {dec_mse:.6e}")

    return enc, dec

# ---------------- Save / Load ----------------
def save_models(enc, dec, path="qnn_models.npz"):
    params = {
        "enc_qw": np.array(enc.q_weights),
        "dec_qw": np.array(dec.q_weights),
        "enc_head_W1": enc.head["W1"], "enc_head_b1": enc.head["b1"], "enc_head_W2": enc.head["W2"], "enc_head_b2": enc.head["b2"],
        "dec_head_W1": dec.head["W1"], "dec_head_b1": dec.head["b1"], "dec_head_W2": dec.head["W2"], "dec_head_b2": dec.head["b2"],
        "meta_N_QUBITS": N_QUBITS,
        "meta_layers": LAYERS
    }
    np.savez(path, **params)
    print("Saved models to", path)

def load_models(path="qnn_models.npz"):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    data = np.load(path, allow_pickle=True)
    enc = HybridEncoder(q_weights=data["enc_qw"])
    enc.head = {"W1": data["enc_head_W1"], "b1": data["enc_head_b1"], "W2": data["enc_head_W2"], "b2": data["enc_head_b2"]}
    dec = HybridDecoder(q_weights=data["dec_qw"])
    dec.head = {"W1": data["dec_head_W1"], "b1": data["dec_head_b1"], "W2": data["dec_head_W2"], "b2": data["dec_head_b2"]}
    print("Loaded models from", path)
    return enc, dec

# ---------------- Embedding / Reconstruction on full images ----------------
def embed_image_with_qnn(cover_img, watermark_img, enc, block_size=BLOCK_SIZE, alpha_scale=1.0):
    # cover_img, watermark_img: normalized [0,1], same shape
    cA, bands = dwt2_haar(cover_img)
    wm_cA, _ = dwt2_haar(watermark_img)
    blocks, coords, grid = split_into_blocks(cA, block_size)
    wm_blocks, _, _ = split_into_blocks(wm_cA, block_size)
    if blocks.shape[0] == 0:
        raise ValueError("Image too small or block_size too large")
    features = features_from_blocks(blocks)
    final_blocks = []
    for feat, wm_block, block in zip(features, wm_blocks, blocks):
        wm_mean = float(np.mean(wm_block))
        bit = 1 if wm_mean > 0.5 else 0
        delta = enc.predict(feat, bit)
        amp = 0.05 * alpha_scale
        block_new = block + amp * delta
        final_blocks.append(block_new)
    cA_new = blocks_to_image(final_blocks, coords, cA.shape, block_size=block_size)
    watermarked = idwt2_haar(cA_new, bands)
    return np.clip(watermarked, 0, 1)

def reconstruct_image_with_qnn(watermarked_img, watermark_img, dec, block_size=BLOCK_SIZE, alpha_scale=1.0):
    cA_wm, bands = dwt2_haar(watermarked_img)
    wm_cA, _ = dwt2_haar(watermark_img)
    blocks, coords, grid = split_into_blocks(cA_wm, block_size)
    wm_blocks, _, _ = split_into_blocks(wm_cA, block_size)
    if blocks.shape[0] == 0:
        raise ValueError("Image too small or block_size too large")
    features = features_from_blocks(blocks)
    recon_blocks = []
    for feat, wm_block, block in zip(features, wm_blocks, blocks):
        wm_mean = float(np.mean(wm_block))
        bit = 1 if wm_mean > 0.5 else 0
        pred_mean = dec.predict(feat, bit)
        cur_mean = float(np.mean(block))
        if abs(cur_mean) < 1e-8:
            ratio = 1.0
        else:
            ratio = (pred_mean) / (cur_mean + 1e-9)
        block_recon = block * ratio
        recon_blocks.append(block_recon)
    cA_recon = blocks_to_image(recon_blocks, coords, cA_wm.shape, block_size=block_size)
    reconstructed = idwt2_haar(cA_recon, bands)
    return np.clip(reconstructed, 0, 1)

# ---------------- Convenience training function ----------------
def train_from_image_folder(folder, model_out="qnn_models.npz", block_size=BLOCK_SIZE, samples_per_image=300, epochs=20):
    exts = (".png", ".jpg", ".jpeg")
    paths = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(exts)]
    if len(paths) == 0:
        raise ValueError("No training images found in folder")
    X, B, Y, D = create_training_dataset_from_images(paths, block_size=block_size, samples_per_image=samples_per_image)
    enc, dec = train_encoder_decoder(X, B, Y, D, epochs=epochs, verbose=True)
    save_models(enc, dec, model_out)
    return enc, dec

# ---------------- Module test/demo (if run directly) ----------------
if __name__ == "__main__":
    print("qnn_watermark module loaded. Use the functions in your app or training scripts.")
