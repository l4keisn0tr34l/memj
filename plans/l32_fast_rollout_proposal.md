# Proposed fast rollout path (external suggestion, UNTESTED)

Source: an external code review of pilot_mm/train.py, pilot/models.py and pilot_mm/models.py at icwm-l32. Apply and test per the prompt; do not trust without the tests.

Three things from reading the actual code shaped these diffs:
 * pilot/models.py is left untouched (matching the invariant in pilot_mm/models.py), with the fast rollout helper placed in pilot_mm/models.py.
 * Bh uses retrieval="learned_content" (q_from="cur", k_from="mem"), so its keys are knet(mem_z(H)) and its query is qnet(emb.z(z_t) + emb.a(a_t)) with no pose (pose only enters mtok and the window tokens).
 * Both compute_loss and loss_backward_exact are wired to --fast_rollout, since Bh runs through loss_backward_exact during the soft phase whenever nch > 1. Other WindowPredictor variants (B, D, E, Geom) automatically fall back to the existing path.
Diff 1: pilot_mm/models.py
--- a/pilot_mm/models.py
+++ b/pilot_mm/models.py
@@ -22,7 +22,7 @@
 import torch.nn.functional as F  # noqa: E402
 
 from pilot import models as gm  # noqa: E402
-from pilot.latent_match import LatentHead, latent_norm  # noqa: E402
+from pilot.latent_match import LatentHead, latent_match_loss, latent_norm  # noqa: E402
 
 assert gm.N_AGE == 25
 DZ = 256
@@ -122,3 +122,95 @@
 def param_report(model):
     return {"encoder": param_count(model.encoder), "predictor": param_count(model.predictor),
             "head": param_count(model.head), "decoder": param_count(model.decoder), "total_trainable": param_count(model)}
+
+
+def fast_rollout_supported(pred):
+    """True for A (retrieval=None) and Bh/Bc (learned_content, cur query, mem key, no rank_info)."""
+    if not isinstance(pred, gm.WindowPredictor):
+        return False
+    if pred.retrieval is None:
+        return True
+    return (pred.retrieval == "learned_content" and pred.q_from == "cur"
+            and pred.k_from == "mem" and pred.rank_info is None)
+
+
+def rollout_window_fast(model, H_sub, A, P, img, rows, s, L, b0=0):
+    """Rollout for A and Bh without full-history embedding or Hr.clone():
+    (1) embeds only the W-frame sliding window each step;
+    (2) for Bh, computes static candidate keys once on H_sub and appends predicted-frame keys only as they
+        become eligible (j <= t - W, i.e. rollout step i >= W + 1).
+    H_sub is H[b0:b1]; rows indexes into A, P, img (global batch), while local_rows = rows - b0 indexes H_sub."""
+    pred = model.predictor
+    W = pred.W
+    T = H_sub.shape[1]
+    NR = rows.shape[0]
+    dev = H_sub.device
+    local_rows = rows - b0
+    rr = torch.arange(NR, device=dev)
+    win_off = torch.arange(-(W - 1), 1, device=dev)
+    pos = torch.arange(W, device=dev)
+    causal = torch.ones(W, W, dtype=torch.bool, device=dev).tril()
+    eye = torch.eye(W, dtype=torch.bool, device=dev)
+
+    idx0 = (s[:, None] + win_off).clamp(min=0)
+    win_H = H_sub[local_rows[:, None], idx0]                                  # [NR, W, DZ]
+
+    use_bh = pred.retrieval == "learned_content"
+    if use_bh:
+        mem_z_real = pred.mem_z(H_sub)                                        # [B_sub, T, DM]
+        key_real_r = pred.knet(mem_z_real)[local_rows]                        # [NR, T, dq]
+        j_all = torch.arange(T, device=dev)
+        gen_zs, gen_mz_list, gen_k_list = [], [], []
+
+    losses, lm_ro = [], []
+    for i in range(L):
+        t_step = s + i
+        idx = t_step[:, None] + win_off
+        valid = idx >= 0
+        idx_c = idx.clamp(min=0)
+        win_A = A[rows[:, None], idx_c]
+        win_P = P[rows[:, None], idx_c]
+        x = pred.emb(win_H, win_A, win_P)                                     # [NR, W, DM]
+        mask = (causal[None] & (valid[:, None, :] | eye[None]))[:, None]      # [NR, 1, W, W]
+
+        mem = bias = None
+        if use_bh:
+            if i >= W + 1:
+                mz_new = pred.mem_z(gen_zs[i - W - 1])                        # [NR, DM]
+                k_new = pred.knet(mz_new)                                     # [NR, dq]
+                gen_mz_list.append(mz_new)
+                gen_k_list.append(k_new)
+            q_in = pred.emb.z(win_H[:, -1:]) + pred.emb.a(win_A[:, -1:].long())
+            q = pred.qnet(q_in)                                               # [NR, 1, dq]
+            real_lim = torch.minimum(t_step - W, s)
+            cand_real = j_all[None, None, :] <= real_lim[:, None, None]
+            if pred.real_upto is not None:
+                cand_real = cand_real & (j_all <= pred.real_upto)[None, None, :]
+            scores = torch.einsum("nmd,ntd->nmt", q, key_real_r).float() / math.sqrt(pred.dq)
+            scores = scores.masked_fill(~cand_real, float("-inf"))
+            n_gen = len(gen_k_list)
+            if n_gen > 0:
+                gen_k = torch.stack(gen_k_list, dim=1)                        # [NR, n_gen, dq]
+                scores_gen = torch.einsum("nmd,ngd->nmg", q, gen_k).float() / math.sqrt(pred.dq)
+                if pred.real_upto is not None:
+                    j_gen = s[:, None, None] + 1 + torch.arange(n_gen, device=dev)[None, None, :]
+                    scores_gen = scores_gen.masked_fill(j_gen > pred.real_upto, float("-inf"))
+                scores = torch.cat([scores, scores_gen], dim=-1)              # [NR, 1, T + n_gen]
+            k = pred.k
+            soft = pred.training and pred.k_train is not None and pred.k_train > k
+            kk = min(pred.k_train if soft else k, T)
+            vals, sel = scores.topk(kk, dim=-1)
+            selv = torch.isfinite(vals)
+            sel = torch.where(selv, sel, torch.full_like(sel, -1))
+            logits = vals.masked_fill(~selv, -1e9)
+            if soft:
+                logw = torch.log_softmax(logits, -1) + torch.log(selv.sum(-1, keepdim=True).clamp(min=1).float())
+            else:
+                logw = torch.log_softmax(logits, -1) + math.log(k)
+            bias = torch.where(selv, logw, torch.zeros_like(logw)).masked_fill(~selv, float("-inf"))
+            if n_gen > 0:
+                is_gen = sel >= T
+                sel_real = sel.clamp(0, T - 1)
+                sel_gen = (sel - T).clamp(min=0)
+                sel_t = torch.where(is_gen, (s[:, None, None] + 1 + sel_gen).clamp(max=T - 1), sel_real)
+                mz = mem_z_real[local_rows[:, None, None], sel_real]
+                gen_mz = torch.stack(gen_mz_list, dim=1)                      # [NR, n_gen, DM]
+                mz = torch.where(is_gen[..., None], gen_mz[rr[:, None, None], sel_gen], mz)
+            else:
+                sel_t = sel.clamp(min=0)
+                mz = mem_z_real[local_rows[:, None, None], sel_t]
+            age = pred.age_bucket(t_step[:, None, None] - sel_t)
+            mtok = mz + pred.emb.pose(P[rows[:, None, None], sel_t]) + pred.age(age)
+            mtok = torch.cat([mtok, pred.null.expand(NR, 1, 1, DM).to(mtok.dtype)], 2)
+            bias = torch.cat([bias, torch.zeros(NR, 1, 1, device=dev)], 2)
+            mem = mtok.reshape(NR, -1, DM)
+            bias = bias.reshape(NR, 1, 1, -1)
+
+        for blk in pred.blocks:
+            x = blk(x, mask=mask, rope_pos=pos, mem=mem, mem_bias=bias)
+        x = x[:, -1]
+        for pad in pred.pads:
+            x = pad(x)
+        h = pred.ln_f(x)[:, None]
+        zhat = model.head(h)
+        losses.append(image_mse(model.decoder(zhat), img[rows, s + i + 1][:, None]))
+        lm_ro.append(latent_match_loss(zhat, H_sub[local_rows, s + i + 1][:, None]))
+        if i + 1 < L:
+            z_next = zhat[:, 0].to(H_sub.dtype)
+            if use_bh:
+                gen_zs.append(z_next)
+            win_H = torch.cat([win_H[:, 1:], z_next[:, None]], dim=1)
+    return losses, lm_ro

Diff 2: pilot_mm/train.py
--- a/pilot_mm/train.py
+++ b/pilot_mm/train.py
@@ -17,7 +17,7 @@
 import numpy as np
 import torch
 
-from .models import MMWorldModel, image_mse, param_report  # sets PILOT_N_AGE=25 before pilot.models
+from .models import MMWorldModel, fast_rollout_supported, image_mse, param_report, rollout_window_fast  # sets PILOT_N_AGE=25 before pilot.models
 from . import dataset as ds
 from pilot.latent_match import latent_match_loss
 from pilot.train import bh_k, lr_at
@@ -78,16 +78,19 @@
             losses.append(image_mse(model.decoder(zhat), img[rows, s + i + 1][:, None]))
             lm_ro.append(latent_match_loss(zhat, H[rows, s + i + 1][:, None]))
     else:
-        Hr, Ar, Pr = H[rows], A[rows], P[rows]
-        OIr = OI[rows] if OI is not None else None
-        for i in range(L):
-            ti = (s + i)[:, None]
-            h, _ = pred.features(Hr, Ar, Pr, ti, OIr, gen)
-            zhat = model.head(h)
-            losses.append(image_mse(model.decoder(zhat), img[rows, s + i + 1][:, None]))
-            lm_ro.append(latent_match_loss(zhat, H[rows, s + i + 1][:, None]))
-            Hr = Hr.clone()
-            Hr[rr, s + i + 1] = zhat[:, 0].to(Hr.dtype)
+        if R.get("fast_rollout") and fast_rollout_supported(pred):
+            losses, lm_ro = rollout_window_fast(model, H, A, P, img, rows, s, L, b0=0)
+        else:
+            Hr, Ar, Pr = H[rows], A[rows], P[rows]
+            OIr = OI[rows] if OI is not None else None
+            for i in range(L):
+                ti = (s + i)[:, None]
+                h, _ = pred.features(Hr, Ar, Pr, ti, OIr, gen)
+                zhat = model.head(h)
+                losses.append(image_mse(model.decoder(zhat), img[rows, s + i + 1][:, None]))
+                lm_ro.append(latent_match_loss(zhat, H[rows, s + i + 1][:, None]))
+                Hr = Hr.clone()
+                Hr[rr, s + i + 1] = zhat[:, 0].to(Hr.dtype)
     loss_ro = torch.stack(losses).mean()
     lm_ro_m = torch.stack(lm_ro).mean()
     loss = loss_tf + loss_ro
@@ -139,9 +142,10 @@
     ap.add_argument("--train_traj", type=int, default=None, help="smoke test only: use a slice")
     ap.add_argument("--rollout_starts", type=int, default=RECIPE["rollout_starts"], help="rollouts per trajectory")
     ap.add_argument("--rollout_len", type=int, default=RECIPE["rollout_len"], help="steps per rollout")
+    ap.add_argument("--fast_rollout", action="store_true", help="window-only embed and cached Bh keys in rollouts")
     args = ap.parse_args(argv)
     snaps = {int(x) for x in args.snap_at.split(",") if x}
-    R = dict(RECIPE, rollout_starts=args.rollout_starts, rollout_len=args.rollout_len)
+    R = dict(RECIPE, rollout_starts=args.rollout_starts, rollout_len=args.rollout_len, fast_rollout=args.fast_rollout)
     name = run_name(args.variant, args.seed, args.lm, args.rollout_starts, args.rollout_len)
     rdir = os.path.join(args.out, name)
     os.makedirs(rdir, exist_ok=True)
@@ -275,18 +279,23 @@
             lm_tf = latent_match_loss(z, Hd[ar, tc + 1])
             sel = torch.arange(c * NR // chunks, (c + 1) * NR // chunks, device=dev)
             rows, sc = rows_all[sel], s[sel]
-            rr = torch.arange(sel.shape[0], device=dev)
-            Hr, Ar, Pr = Hd[rows], A[rows], P[rows]
-            OIr = OI[rows] if OI is not None else None
-            lro, lmro = [], []
-            for i in range(L):
-                h = feat(Hr, Ar, Pr, (sc + i)[:, None], OIr, gen)
-                zh = model.head(h)
-                lro.append(image_mse(model.decoder(zh), img[rows, sc + i + 1][:, None]))
-                lmro.append(latent_match_loss(zh, Hd[rows, sc + i + 1][:, None]))
-                Hr = Hr.clone()
-                Hr[rr, sc + i + 1] = zh[:, 0].to(Hr.dtype)
+            if R.get("fast_rollout") and not ckpt and fast_rollout_supported(pred):
+                i0, i1 = c * NR // chunks, (c + 1) * NR // chunks
+                b0, b1 = i0 // nR, (i1 - 1) // nR + 1
+                lro, lmro = rollout_window_fast(model, Hd[b0:b1], A, P, img, rows, sc, L, b0=b0)
+            else:
+                rr = torch.arange(sel.shape[0], device=dev)
+                Hr, Ar, Pr = Hd[rows], A[rows], P[rows]
+                OIr = OI[rows] if OI is not None else None
+                lro, lmro = [], []
+                for i in range(L):
+                    h = feat(Hr, Ar, Pr, (sc + i)[:, None], OIr, gen)
+                    zh = model.head(h)
+                    lro.append(image_mse(model.decoder(zh), img[rows, sc + i + 1][:, None]))
+                    lmro.append(latent_match_loss(zh, Hd[rows, sc + i + 1][:, None]))
+                    Hr = Hr.clone()
+                    Hr[rr, sc + i + 1] = zh[:, 0].to(Hr.dtype)
             l_ro, lm_ro = torch.stack(lro).mean(), torch.stack(lmro).mean()
             part = (l_tf + (lm * lm_tf if lm > 0 else 0)) / chunks + (l_ro + (lm * lm_ro if lm > 0 else 0)) / chunks
         part.backward()

What Could Make Selected Memories Differ from the Current Code
Mathematically, the candidate set {0, ..., t - W}, mask, kk, log_softmax, bias, and mtok are identical. Two low-level effects can still cause sel to differ in edge cases:
 * Floating-point rounding from changed GEMM batch/sequence shapes (especially in bf16):
   * emb now runs on [NR, 16] instead of [NR, 1001].
   * mem_z and knet now run on [B_sub, 1001] (static) and [NR] (one newly eligible predicted frame at a time) instead of [NR, 1001].
   * For i >= W + 1, scores_gen is computed in a separate einsum over n_gen instead of inside the single T-wide einsum.
   * Different matrix-multiply leading dimensions cause cuBLAS to pick different tile splits/accumulation orders, introducing 1-ULP differences in q, key, and zhat (which can compound slightly across rollout steps). In the narrowing/hard phase (kk < T), if two candidates sit within ~1 ULP at the kk-th cutoff, one can swap for the other. In the full soft phase (kk == T), the set of valid candidates is unchanged—only their order inside topk can change.
 * Exact score ties for i >= W + 1:
   * When i >= W + 1, generated candidates (s + 1 .. s + i - W) are appended at indices T .. T + n_gen - 1 instead of sitting at their original timeline slots s + 1 .. s + i - W. If a generated frame and a real frame have bit-identical scores right at the kk-th boundary, torch.topk's tie-breaking can pick differently. (For i <= W, n_gen == 0, so candidate indices and order are identical to the original code.)
