"""
halo_encoder -- HALO's own encoder, called exactly the way sem_gridmap does.

Only this file touches torch and the model.  It hands back numpy arrays, and
the relevancy formula itself lives in halo_core (tested on its own).

Needs the GPU memory HALO's sem_gridmap_node normally holds, so stop that node
first:  pkill -f sem_gridmap_node
"""
import time

import numpy as np

import halo_core as hc

CONFIG = '/root/ros2_ws/src/HALO/air_sem_gridmap/config/config.yaml'
import os as _os
TEXT_CACHE = _os.environ.get('HALO_TEXT_CACHE',
                            '/root/halo/v2_results/text_cache.npz')

# the prompt used throughout; the first entry is the positive class
PROMPT = ['a car seen from above', 'building rooftop', 'asphalt road', 'green grass']
# alternatives, used only to find out which prompt HALO's grid was built with
CANDIDATE_PROMPTS = {
    'ours': PROMPT,
    'halo_default': ['somewhere with a car accident', 'building', 'grass'],
    'plain': ['car', 'building', 'road', 'grass'],
}


def load_config(path=CONFIG):
    import yaml
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if isinstance(cfg, dict) and len(cfg) == 1 and 'sem_gridmap' in cfg:
        cfg = cfg['sem_gridmap']
    return cfg


class HaloEncoder:
    def __init__(self, config_path=CONFIG):
        import torch
        self.torch = torch
        self.cfg = load_config(config_path)
        self.npos = int(self.cfg.get('num_positive_classes', 1))
        from air_sem_gridmap.sem_gridmap import SemGridMap
        self.g = SemGridMap(self.cfg)
        self.g.publish_pointcloud = False
        self.cuda = torch.cuda.is_available()
        self.target = None
        self._text = {}
        self.ms = []

    def free_vram_gb(self):
        if not self.cuda:
            return None
        free, _ = self.torch.cuda.mem_get_info()
        return free / 1e9

    def _disk_cache(self):
        if not hasattr(self, '_disk'):
            self._disk = {}
            try:
                with np.load(TEXT_CACHE, allow_pickle=False) as z:
                    self._disk = {k: z[k].astype(np.float32) for k in z.files}
            except (OSError, ValueError):
                pass
        return self._disk

    def _disk_save(self):
        try:
            import os
            os.makedirs(os.path.dirname(TEXT_CACHE), exist_ok=True)
            tmp = TEXT_CACHE + '.tmp.npz'
            np.savez_compressed(tmp, **self._disk)
            os.replace(tmp, TEXT_CACHE)
        except OSError:
            pass                             # a convenience, never fatal

    def text(self, prompts):
        """Text features exactly as HALO makes them: set_text_prompt() fills
        _cached_prompt_embedding (the path every earlier script used).
        Embeddings persist in TEXT_CACHE: the ~0.5 s/word cost of encoding
        the word bank is paid once per machine, not once per run."""
        key = tuple(prompts)
        if key not in self._text:
            disk = self._disk_cache()
            fd = self.cfg.get('feature_dim')
            if all(p in disk for p in prompts):
                t = np.stack([disk[p] for p in prompts])
                if fd is None or t.shape[1] == fd:   # reject a foreign cache
                    self._text[key] = t
        if key not in self._text:
            with self.torch.no_grad():
                self.g.set_text_prompt(list(prompts))
            t = self.g._cached_prompt_embedding
            if not isinstance(t, np.ndarray):
                t = t.float().cpu().numpy()
            t = np.asarray(t, np.float32)
            if t.ndim == 1:
                t = t[None, :]
            if t.shape[0] != len(prompts):
                raise RuntimeError(f'HALO 给了 {t.shape[0]} 个文本特征, 提示词有 {len(prompts)} 个')
            self._text[key] = t
            for p, row in zip(prompts, t):
                self._disk_cache()[p] = row.astype(np.float32)
            self._disk_save()
        return self._text[key]

    def _encode(self, rgb, size, mode):
        torch = self.torch
        F = torch.nn.functional
        g = self.g
        x = torch.from_numpy(np.ascontiguousarray(rgb)).float()
        x = x.permute(2, 0, 1).unsqueeze(0).to(g.device) / 255.0
        x = F.interpolate(x, size=size, mode=mode) if mode == 'nearest' else \
            F.interpolate(x, size=size, mode=mode, align_corners=False)
        g.encoder.input_resolution = size
        with torch.no_grad():
            f = g.encoder.encode_image_to_feat_map(x)
            f = g.encoder.align_spatial_features_with_language(f)
        return f.squeeze(0).float().cpu().numpy()

    def features(self, rgb):
        """Whole frame, resized the way sem_gridmap.process_measurement does."""
        if self.target is None:
            self.target = tuple(self.g.encoder.get_nearest_size(rgb.shape[0], rgb.shape[1]))
        if self.cuda:
            self.torch.cuda.synchronize()
        t0 = time.time()
        f = self._encode(rgb, self.target, 'nearest')
        if self.cuda:
            self.torch.cuda.synchronize()
        self.ms.append(1000 * (time.time() - t0))
        return f

    def features_tiled(self, rgb, n=2):
        """Each of n x n tiles upscaled to the FULL model input, then stitched,
        so each patch covers 1/n of the ground it covers in features()."""
        if self.target is None:
            self.target = tuple(self.g.encoder.get_nearest_size(rgb.shape[0], rgb.shape[1]))
        Hh, Ww = rgb.shape[:2]
        rows = []
        for i in range(n):
            cols = []
            for j in range(n):
                tile = rgb[i * Hh // n:(i + 1) * Hh // n, j * Ww // n:(j + 1) * Ww // n]
                cols.append(self._encode(tile, self.target, 'bilinear'))
            rows.append(np.concatenate(cols, axis=2))
        return np.concatenate(rows, axis=1)

    def selftest(self, log=print):
        """One frame through the whole path; fails loudly if anything is off."""
        rng = np.random.default_rng(0)
        rgb = rng.integers(0, 255, (hc.H, hc.W, 3)).astype(np.uint8)
        f = self.features(rgb)
        if f.ndim != 3 or not np.isfinite(f).all():
            raise RuntimeError(f'编码器输出形状/数值不对: {f.shape}')
        t = self.text(PROMPT)
        if t.shape[1] != f.shape[0]:
            raise RuntimeError(f'图像特征 {f.shape[0]} 维, 文本特征 {t.shape[1]} 维, 对不上')
        R = hc.relevancy_from_features(f, t, self.npos)
        if R.min() < 0 or R.max() > 1:
            raise RuntimeError('relevancy 超出 [0, 1]')
        Rt = self.relevancy_tiled(rgb)
        log(f'编码器自检通过: 输入 {self.target}, 特征图 {f.shape[0]}x{f.shape[1]}x{f.shape[2]} '
            f'(一格 {hc.W / f.shape[2]:.0f} px), 切块 {Rt.shape[0]}x{Rt.shape[1]}, '
            f'正类数 {self.npos}, 编码 {self.ms[-1]:.0f} ms'
            + (f', 显存剩余 {self.free_vram_gb():.1f} GB' if self.cuda else ', 没有 GPU (会很慢)'))
        return f.shape

    def relevancy(self, rgb, prompts=PROMPT):
        return hc.relevancy_from_features(self.features(rgb), self.text(prompts), self.npos)

    def relevancy_many(self, rgb, prompt_sets):
        """One encoder pass, relevancy for several prompts: {name: map}."""
        f = self.features(rgb)
        return {k: hc.relevancy_from_features(f, self.text(p), self.npos)
                for k, p in prompt_sets.items()}

    def relevancy_tiled(self, rgb, prompts=PROMPT, n=2):
        return hc.relevancy_from_features(self.features_tiled(rgb, n), self.text(prompts),
                                          self.npos)
