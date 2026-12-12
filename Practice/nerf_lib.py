from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import List

import numpy as np
import pycolmap
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class PositionalEncoder(nn.Module):
    def __init__(self, frq: int, include_input: bool = True):
        super().__init__()
        self.frq_bands = 2**torch.arange(0, frq) * torch.pi
        self.include_input = include_input

    def forward(self, x: torch.Tensor):
        out: List[torch.Tensor] = [x] if self.include_input else []  # FIX: keep raw x -> 3 + 3*2*frq dims (63 / 27)
        for frq in self.frq_bands.to(x.device):
            out.append(torch.sin(x * frq))
            out.append(torch.cos(x * frq))
        return torch.cat(out, dim=-1)


class MLP(nn.Module):
    def __init__(self, pos_dim: int, dir_dim: int, hidden_dim: int):
        super().__init__()

        self.layers = nn.ModuleList()
        for i in range(8):
            if i == 0:
                in_dim = pos_dim
            elif i == 4:
                in_dim = hidden_dim + pos_dim
            else:
                in_dim = hidden_dim
            self.layers.append(nn.Linear(in_dim, hidden_dim))

        self.density_head = nn.Linear(hidden_dim, 1)
        self.feature_head = nn.Linear(hidden_dim, hidden_dim)

        self.color_layer = nn.Linear(hidden_dim + dir_dim, hidden_dim // 2)
        self.rgb_head = nn.Linear(hidden_dim // 2, 3)

    def forward(self, x_enc: torch.Tensor, d_enc: torch.Tensor): # both should be positionally encoded
        h = x_enc
        for i, layer in enumerate(self.layers):
            if i == 4:
                h = torch.cat([h, x_enc], dim=-1)
            h = F.relu(layer(h))

        density = F.relu(self.density_head(h))

        features = self.feature_head(h)
        hidden_color = F.relu(self.color_layer(torch.cat([features, d_enc], dim=-1)))
        rgb = torch.sigmoid(self.rgb_head(hidden_color))
        return rgb, density


def get_rays(H: int, W: int, K, c2w: torch.Tensor):
    fx, fy, cx, cy = (K, K, W * 0.5, H * 0.5) if isinstance(K, (int, float)) else K
    device = c2w.device
    u, v = torch.meshgrid(
        torch.arange(W, dtype=torch.float32, device=device) + 0.5,
        torch.arange(H, dtype=torch.float32, device=device) + 0.5,
        indexing="xy"
    )

    dirs = torch.stack([(u - cx) / fx, -(v - cy) / fy, -torch.ones_like(u)], dim=-1)

    rays_d = (c2w[:3, :3] @ dirs[..., None]).squeeze(-1)
    rays_d /= torch.norm(rays_d, dim=-1, keepdim=True)

    rays_o = c2w[:3, 3].expand(rays_d.shape)
    return rays_o, rays_d


def sample_stratified(rays_o: torch.Tensor, rays_d: torch.Tensor, near: float, far: float, n_samples: int, perturb: bool = True):
    n_rays = rays_o.shape[:-1]
    t_vals = torch.linspace(near, far, steps=n_samples, device=rays_o.device).expand(*n_rays, n_samples)

    if perturb:
        mids = 0.5 * (t_vals[..., 1:] + t_vals[..., :-1])
        upper = torch.cat([mids, t_vals[..., -1:]], dim=-1)
        lower = torch.cat([t_vals[..., :1], mids], dim=-1)
        t_vals = lower + (upper - lower) * torch.rand_like(t_vals)

    pts = rays_o[..., None, :] + rays_d[..., None, :] * t_vals[..., :, None]
    return pts, t_vals


def sample_pdf(bins: torch.Tensor, weights: torch.Tensor, n_samples: int):
    weights = weights + 1e-5
    pdf = weights / torch.sum(weights, dim=-1, keepdim=True)
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=-1)

    u = torch.rand(list(cdf.shape[:-1]) + [n_samples], device=bins.device).contiguous()

    inds = torch.searchsorted(cdf, u, right=True)
    below = torch.clamp(inds - 1, min=0)
    above = torch.clamp(inds, max=cdf.shape[-1] - 1)
    inds_g = torch.stack([below, above], dim=-1)

    cdf_g = torch.gather(cdf.unsqueeze(1).expand(-1, n_samples, -1), 2, inds_g)
    bins_g = torch.gather(bins.unsqueeze(1).expand(-1, n_samples, -1), 2, inds_g)

    denom = cdf_g[..., 1] - cdf_g[..., 0]
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    t = (u - cdf_g[..., 0]) / denom
    return bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])


def volume_render(rgb: torch.Tensor, sigma: torch.Tensor, t_vals: torch.Tensor, rays_d: torch.Tensor):
    dists = t_vals[..., 1:] - t_vals[..., :-1]
    dists = torch.cat([dists, torch.tensor([1e10], device=dists.device).expand(dists[..., :1].shape)], dim=-1)
    dists = dists * torch.norm(rays_d[..., None, :], dim=-1)

    alpha = 1.0 - torch.exp(-sigma.squeeze(-1) * dists)

    transmittance = torch.cumprod(
        torch.cat([torch.ones((alpha.shape[0], 1), device=alpha.device), 1.0 - alpha + 1e-10], dim=-1),
        dim=-1
    )[:, :-1]

    weights = transmittance * alpha
    rgb_map = torch.sum(weights[..., None] * rgb, dim=-2)
    depth_map = torch.sum(weights * t_vals, dim=-1)
    return rgb_map, weights, depth_map

def prepare_images(src_dir: Path, dst_dir: Path, max_side: int = 800):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(src_dir).iterdir()):
        if f.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        im = Image.open(f).convert("RGB")
        s = max_side / max(im.size)
        im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS).save(dst_dir / f"{f.stem}.jpg", quality=95) # type: ignore


def run_colmap(src_dir, work_dir, max_side: int = 800, force: bool = False):
    src_dir, work_dir = Path(src_dir), Path(work_dir)
    out_sparse, out_images = work_dir / "undistorted" / "sparse", work_dir / "undistorted" / "images"
    if out_sparse.exists() and not force:
        print(f"COLMAP output already exists in {work_dir} (pass force=True to redo it)")
        return out_sparse, out_images
    if work_dir.exists():
        shutil.rmtree(work_dir)

    img_dir, db_path, sparse_dir = work_dir / "images", work_dir / "database.db", work_dir / "sparse"
    prepare_images(src_dir, img_dir, max_side)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    pycolmap.extract_features(db_path, img_dir, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=pycolmap.ImageReaderOptions(camera_model="SIMPLE_RADIAL"))
    pycolmap.match_exhaustive(db_path)
    recs = pycolmap.incremental_mapping(db_path, img_dir, sparse_dir)
    best_id = max(recs, key=lambda k: recs[k].num_reg_images())
    rec = recs[best_id]
    n_imgs = len(list(img_dir.iterdir()))
    print(f"registered {rec.num_reg_images()}/{n_imgs} images, {rec.num_points3D()} points, "
          f"mean reprojection error {rec.compute_mean_reprojection_error():.3f}px")
    pycolmap.undistort_images(work_dir / "undistorted", sparse_dir / str(best_id), img_dir)
    return out_sparse, out_images


def load_colmap_scene(rec_dir, img_dir, downscale=4):
    rec = pycolmap.Reconstruction(rec_dir)
    cam = next(iter(rec.cameras.values()))
    fx, fy, cx, cy = cam.params
    W, H = cam.width // downscale, cam.height // downscale
    sx, sy = W / cam.width, H / cam.height
    K = (fx * sx, fy * sy, cx * sx, cy * sy)

    names, c2ws, imgs = [], [], []
    for img in sorted(rec.images.values(), key=lambda im: im.name):
        w2c = np.eye(4)
        w2c[:3] = img.cam_from_world().matrix()
        c2w = np.linalg.inv(w2c)
        c2w[:3, 1:3] *= -1
        c2ws.append(c2w)
        names.append(img.name)
        im = Image.open(Path(img_dir) / img.name).convert("RGB").resize((W, H), Image.LANCZOS) # type: ignore
        imgs.append(np.asarray(im, dtype=np.float32) / 255.0)
    c2ws = np.stack(c2ws)
    pts = np.stack([p.xyz for p in rec.points3D.values()])

    A, b = np.zeros((3, 3)), np.zeros(3)
    for c in c2ws:
        d = -c[:3, 2]; P = np.eye(3) - np.outer(d, d)
        A += P; b += P @ c[:3, 3]
    center = np.linalg.solve(A, b)
    scale = 4.0 / np.linalg.norm(c2ws[:, :3, 3] - center, axis=-1).mean()
    c2ws[:, :3, 3] = (c2ws[:, :3, 3] - center) * scale
    pts = (pts - center) * scale

    depths = []
    for c in c2ws:
        z = (pts - c[:3, 3]) @ -c[:3, 2]
        depths.append(z[z > 0])
    depths = np.concatenate(depths)
    near, far = 0.8 * np.percentile(depths, 0.5), 1.2 * np.percentile(depths, 99.5)

    r = np.linalg.norm(pts, axis=-1)
    core = pts[r < np.percentile(r, 90)]
    up = np.linalg.svd(core - core.mean(0), full_matrices=False)[2][-1]
    if (c2ws[:, :3, 3] @ up).mean() < 0:
        up = -up
    return dict(images=np.stack(imgs), c2ws=c2ws.astype(np.float32), K=K, H=H, W=W,
                near=float(near), far=float(far), up=up, names=names, points=pts)


class NeRF:
    def __init__(self, near: float, far: float, n_coarse: int = 48, n_fine: int = 48,
                 hidden_dim: int = 128, lr: float = 5e-4, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.near, self.far, self.n_coarse, self.n_fine = near, far, n_coarse, n_fine
        self.pos_enc = PositionalEncoder(10)
        self.dir_enc = PositionalEncoder(4)
        self.coarse_net = MLP(pos_dim=63, dir_dim=27, hidden_dim=hidden_dim).to(self.device)
        self.fine_net = MLP(pos_dim=63, dir_dim=27, hidden_dim=hidden_dim).to(self.device)
        self.optimizer = torch.optim.Adam(
            list(self.coarse_net.parameters()) + list(self.fine_net.parameters()), lr=lr)
        self.iter = 0
        self.history: List[dict] = []

    def forward(self, rays_o, rays_d, perturb: bool = True):
        pts_c, t_vals_c = sample_stratified(rays_o, rays_d, self.near, self.far, self.n_coarse, perturb)
        dirs_c = rays_d[:, None, :].expand_as(pts_c)
        rgb_c, sigma_c = self.coarse_net(self.pos_enc(pts_c), self.dir_enc(dirs_c))
        rgb_map_c, weights_c, _ = volume_render(rgb_c, sigma_c, t_vals_c, rays_d)

        t_vals_mid = 0.5 * (t_vals_c[..., 1:] + t_vals_c[..., :-1])
        t_vals_f = sample_pdf(t_vals_mid, weights_c[..., 1:-1], self.n_fine).detach()
        t_vals_all, _ = torch.sort(torch.cat([t_vals_c, t_vals_f], dim=-1), dim=-1)

        pts_all = rays_o[..., None, :] + rays_d[..., None, :] * t_vals_all[..., :, None]
        dirs_all = rays_d[:, None, :].expand_as(pts_all)
        rgb_f, sigma_f = self.fine_net(self.pos_enc(pts_all), self.dir_enc(dirs_all))
        rgb_map_f, _, depth_f = volume_render(rgb_f, sigma_f, t_vals_all, rays_d)
        return rgb_map_c, rgb_map_f, depth_f

    def train_step(self, batch_rays_o, batch_rays_d, target_rgb):
        self.optimizer.zero_grad()
        rgb_c, rgb_f, _ = self.forward(batch_rays_o, batch_rays_d)
        loss = F.mse_loss(rgb_c, target_rgb) + F.mse_loss(rgb_f, target_rgb)
        loss.backward()
        self.optimizer.step()
        return loss.item(), F.mse_loss(rgb_f, target_rgb).item()

    @torch.no_grad()
    def render_image(self, H, W, K, c2w, chunk_size: int = 4096):
        c2w = torch.as_tensor(c2w, dtype=torch.float32, device=self.device)
        rays_o, rays_d = get_rays(H, W, K, c2w)
        rays_o, rays_d = rays_o.reshape(-1, 3), rays_d.reshape(-1, 3)
        rgbs, depths = [], []
        for i in range(0, rays_o.shape[0], chunk_size):
            _, rgb_f, depth_f = self.forward(rays_o[i:i + chunk_size], rays_d[i:i + chunk_size], perturb=False)
            rgbs.append(rgb_f.cpu()); depths.append(depth_f.cpu())
        return torch.cat(rgbs).reshape(H, W, 3).numpy(), torch.cat(depths).reshape(H, W).numpy()

    def save(self, path, scene_meta: dict):
        torch.save(dict(coarse=self.coarse_net.state_dict(), fine=self.fine_net.state_dict(),
                        optim=self.optimizer.state_dict(), iter=self.iter, history=self.history,
                        near=self.near, far=self.far, n_coarse=self.n_coarse, n_fine=self.n_fine,
                        scene=scene_meta), path)

    @classmethod
    def load(cls, path, device=None):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(ck["near"], ck["far"], ck["n_coarse"], ck["n_fine"], device=device)
        model.coarse_net.load_state_dict(ck["coarse"]); model.fine_net.load_state_dict(ck["fine"])
        model.optimizer.load_state_dict(ck["optim"])
        model.iter, model.history = ck["iter"], ck["history"]
        return model, ck["scene"]


def psnr(mse: float) -> float:
    return float(-10.0 * np.log10(max(mse, 1e-10)))


def scene_meta(scene: dict) -> dict:
    """The parts of a scene needed to render novel views later (no images)."""
    return {k: scene[k] for k in ("c2ws", "K", "H", "W", "near", "far", "up", "names", "points")}


def build_rays(scene: dict, ids, device):
    all_o, all_d, all_rgb = [], [], []
    for i in ids:
        o, d = get_rays(scene["H"], scene["W"], scene["K"], torch.from_numpy(scene["c2ws"][i]))
        all_o.append(o.reshape(-1, 3)); all_d.append(d.reshape(-1, 3))
        all_rgb.append(torch.from_numpy(scene["images"][i]).reshape(-1, 3))
    return [torch.cat(x).to(device) for x in (all_o, all_d, all_rgb)]


def train_nerf(model: NeRF, scene: dict, n_iters: int, ckpt_path, val_idx: int, batch_size: int = 512,
               log_every: int = 250, eval_every: int = 1000, lr_final: float = 5e-5):
    train_ids = [i for i in range(len(scene["images"])) if i != val_idx]
    rays_o, rays_d, rgbs = build_rays(scene, train_ids, model.device)
    val_c2w, val_img = scene["c2ws"][val_idx], scene["images"][val_idx]
    print(f"{len(train_ids)} train views / 1 held-out view, {rays_o.shape[0]:,} rays, "
          f"{scene['W']}x{scene['H']} px, device={model.device}")

    lr0 = model.optimizer.param_groups[0]["lr"] if model.iter == 0 else 5e-4
    t0, it0 = time.time(), model.iter
    while model.iter < n_iters:
        for g in model.optimizer.param_groups:
            g["lr"] = lr0 * (lr_final / lr0) ** (model.iter / n_iters)
        idx = torch.randint(0, rays_o.shape[0], (batch_size,), device=model.device)
        loss, mse_f = model.train_step(rays_o[idx], rays_d[idx], rgbs[idx])
        model.iter += 1

        if model.iter % log_every == 0 or model.iter == n_iters:
            rec = dict(iter=model.iter, loss=loss, train_psnr=psnr(mse_f))
            msg = (f"iter {model.iter:5d}/{n_iters}  loss {loss:.4f}  train PSNR {psnr(mse_f):5.2f}  "
                   f"{(time.time() - t0) / (model.iter - it0):.2f}s/it")
            if model.iter % eval_every == 0 or model.iter == n_iters:
                img, _ = model.render_image(scene["H"], scene["W"], scene["K"], val_c2w)
                rec["val_psnr"] = psnr(float(np.mean((img - val_img) ** 2)))
                msg += f"  | held-out PSNR {rec['val_psnr']:5.2f}"
                model.history.append(rec)
                model.save(ckpt_path, scene_meta(scene))
            else:
                model.history.append(rec)
            print(msg, flush=True)
    return model


def look_at(eye, target, up):
    z = eye - target; z /= np.linalg.norm(z)
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, eye
    return c2w


def orbit_path(meta: dict, n_frames: int = 120, radius_scale: float = 1.0, height_wobble: float = 0.25):
    up = np.asarray(meta["up"], dtype=np.float64)
    cams = meta["c2ws"][:, :3, 3].astype(np.float64)
    a = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0]); a /= np.linalg.norm(a)
    b = np.cross(up, a)
    heights = cams @ up
    horiz = cams - heights[:, None] * up
    radius = np.linalg.norm(horiz, axis=-1).mean() * radius_scale
    height = heights.mean()
    az = np.sort(np.arctan2(horiz @ b, horiz @ a))

    gaps = np.diff(np.concatenate([az, az[:1] + 2 * np.pi]))
    if gaps.max() < np.pi / 2:
        thetas = az[0] + np.linspace(0, 2 * np.pi, n_frames, endpoint=False)
    else:
        start = az[(np.argmax(gaps) + 1) % len(az)]
        span = gaps.sum() - gaps.max()
        s = 0.5 - 0.5 * np.cos(np.linspace(0, 2 * np.pi, n_frames, endpoint=False))
        thetas = start + 0.05 * span + 0.9 * span * s

    t = np.linspace(0, 2 * np.pi, n_frames, endpoint=False)
    hs = height * (1 + height_wobble * np.sin(2 * t))
    target = np.zeros(3)
    return np.stack([look_at(radius * (np.cos(th) * a + np.sin(th) * b) + h * up, target, up)
                     for th, h in zip(thetas, hs)])


def colorize_depth(depth, near, far):
    import matplotlib
    d = np.clip((depth - near) / (far - near), 0, 1)
    return matplotlib.colormaps["turbo"](1 - d)[..., :3].astype(np.float32)


def render_path(model: NeRF, meta: dict, c2ws, scale: float = 1.0, verbose: bool = True):
    H, W = int(meta["H"] * scale), int(meta["W"] * scale)
    K = tuple(k * scale for k in meta["K"])
    rgbs, depths, t0 = [], [], time.time()
    for i, c2w in enumerate(c2ws):
        rgb, depth = model.render_image(H, W, K, c2w)
        rgbs.append(rgb); depths.append(depth)
        if verbose and ((i + 1) % 10 == 0 or i + 1 == len(c2ws)):
            print(f"rendered {i + 1}/{len(c2ws)} frames ({time.time() - t0:.0f}s)", flush=True)
    return np.stack(rgbs), np.stack(depths)


def write_video(frames, path, fps: int = 24, upscale: int = 1):
    frames = (np.clip(frames, 0, 1) * 255).astype(np.uint8)
    if upscale > 1:
        frames = frames.repeat(upscale, axis=1).repeat(upscale, axis=2)
    n, h, w, _ = frames.shape
    h2, w2 = h - h % 2, w - w % 2
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w2}x{h2}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(path)]
    subprocess.run(cmd, input=np.ascontiguousarray(frames[:, :h2, :w2]).tobytes(), check=True)
    return path
