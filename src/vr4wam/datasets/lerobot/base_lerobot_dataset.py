# Adapted from GalaxeaVLA (https://github.com/OpenGalaxea/GalaxeaVLA), Apache-2.0 code of commit 318207fe (before its license change).
# Modified for VR4WAM; see THIRD_PARTY_NOTICES.md.
import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Any, DefaultDict
from tqdm import tqdm
from .lerobot.lerobot_dataset import LeRobotDatasetMetadata, MultiLeRobotDataset

from concurrent.futures import ThreadPoolExecutor, as_completed
import traceback
from vr4wam.utils.logging_config import get_logger
from .processors.base_processor import BaseProcessor
from .episode_subset import build_subset_protocol, select_episodes_per_task

logger = get_logger(__name__)

MAX_GETITEM_ATTEMPT = 5


class BaseLerobotDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dirs: List[str],
        # shapes
        shape_meta: Dict[str, Any],
        action_size: int = 1,
        past_action_size: int = 0,  # Excludes the current frame
        obs_size: int = 1,  # should be
        past_obs_size: int = 0,
        # train vs val
        val_set_proportion: float = 0.05,
        is_training_set: bool = False,
        seed: int = 42,
        # sampling
        global_sample_stride: int = 1,
        # Limited-data protocol: select the same deterministic K episodes for
        # every task. None preserves the full-data behavior exactly.
        episodes_per_task: Optional[int] = None,
        episode_subset_seed: int = 42,
        expected_episode_subset_sha256: Optional[str] = None,
        past_window_frames: int = 0,
        past_window_stride: int = 1,
        video_backend: str = "pyav",
        strict_loading: bool = False,
    ):
        assert len(dataset_dirs) > 0, "At least one dataset directory is required"
        assert past_action_size == 0
        assert past_obs_size == 0
        assert action_size == obs_size - 1, (
            "In this dataset, action_size should be obs_size - 1"
        )
        self.past_window_frames = int(past_window_frames)
        self.past_window_stride = int(past_window_stride)
        if self.past_window_frames < 0 or (
            self.past_window_frames and self.past_window_stride < 1
        ):
            raise ValueError(
                f"past_window_frames must be >= 0 and past_window_stride >= 1; got "
                f"{past_window_frames}/{past_window_stride}."
            )

        self.dataset_dirs = dataset_dirs
        self.shape_meta = shape_meta
        self.action_size = action_size
        self.past_action_size = past_action_size
        self.obs_size = obs_size
        self.video_backend = video_backend
        self.strict_loading = strict_loading
        self.processor = None  # Will be set externally
        self._native_teacher_image_indices: Optional[tuple[int, ...]] = None
        self._native_teacher_payload: Optional[tuple[int, torch.Tensor]] = None
        self._native_teacher_images_are_selected = False
        metas = []
        for ds_dir in dataset_dirs:
            ds_root = Path(ds_dir)
            repo_id = ds_dir
            meta = LeRobotDatasetMetadata(repo_id=repo_id, root=ds_root)
            metas.append(meta)

        fps_list = [m.fps for m in metas]
        assert len(set(fps_list)) == 1, (
            f"All dataset_dirs must have the same fps, got {fps_list}"
        )
        fps = fps_list[0]

        self.global_sample_stride = global_sample_stride

        self.val_set_proportion = val_set_proportion
        self.is_training_set = is_training_set

        self.image_meta = shape_meta["images"]
        self.state_meta = shape_meta["state"]
        self.action_meta = shape_meta["action"]

        delta_timestamps = {}
        for meta in self.image_meta:
            key = meta["key"]
            meta["lerobot_key"] = (
                f"observation.images.{key}"
                if key != "default"
                else "observation.images"
            )
            delta_timestamps[meta["lerobot_key"]] = self._past_window_deltas(
                self.past_window_frames,
                self.past_window_stride,
                global_sample_stride,
                fps,
            ) + [
                (t * global_sample_stride) / fps
                for t in range(-past_obs_size, -past_obs_size + obs_size)
            ]

        for meta in self.state_meta:
            key = meta["key"]
            meta["lerobot_key"] = (
                f"observation.state.{key}" if key != "default" else "observation.state"
            )
            delta_timestamps[meta["lerobot_key"]] = [
                (t * global_sample_stride) / fps
                for t in range(-past_obs_size, -past_obs_size + obs_size)
            ]

        for meta in self.action_meta:
            key = meta["key"]
            meta["lerobot_key"] = f"action.{key}" if key != "default" else "action"
            delta_timestamps[meta["lerobot_key"]] = [
                (t * global_sample_stride) / fps
                for t in range(-past_action_size, -past_action_size + action_size)
            ]

        episodes = {}
        if val_set_proportion < 1e-6:
            for meta in metas:
                episodes.update({meta.repo_id: list(range(meta.total_episodes))})
        else:
            for meta in metas:
                split_idx = int(meta.total_episodes * (1 - val_set_proportion))
                # random shuffle episode indices before splitting
                episode_indices = list(range(meta.total_episodes))
                rng = np.random.default_rng(seed)
                rng.shuffle(episode_indices)
                if self.is_training_set:
                    episodes.update(
                        {meta.repo_id: [episode_indices[i] for i in range(split_idx)]}
                    )
                else:
                    episodes.update(
                        {
                            meta.repo_id: [
                                episode_indices[i]
                                for i in range(split_idx, meta.total_episodes)
                            ]
                        }
                    )

        self.episode_subset_protocol = None
        if expected_episode_subset_sha256 is not None and episodes_per_task is None:
            raise ValueError(
                "expected_episode_subset_sha256 requires episodes_per_task to be set."
            )
        if episodes_per_task is not None:
            dataset_records = []
            for meta in metas:
                selected, record = select_episodes_per_task(
                    meta.episodes,
                    episodes[meta.repo_id],
                    episodes_per_task=int(episodes_per_task),
                    seed=int(episode_subset_seed),
                    dataset_name=Path(meta.repo_id).name,
                )
                episodes[meta.repo_id] = selected
                dataset_records.append(record)
            self.episode_subset_protocol = build_subset_protocol(
                dataset_records,
                episodes_per_task=int(episodes_per_task),
                seed=int(episode_subset_seed),
                expected_selection_sha256=expected_episode_subset_sha256,
            )

        self.multi_dataset = MultiLeRobotDataset(
            dataset_dirs=self.dataset_dirs,
            episodes=episodes,
            delta_timestamps=delta_timestamps,
            # Keep the legacy PyAV default; safe same-video recovery is opt-in.
            video_backend=self.video_backend,
        )

        # HACK: lerobot 3.0 will fix this
        episode_data_index = []
        end_index = 0
        for dataset in self.multi_dataset._datasets:
            multi_episode_data_index = {
                "from": dataset.episode_data_index["from"] + end_index,
                "to": dataset.episode_data_index["to"] + end_index,
            }
            episode_data_index.append(multi_episode_data_index)
            end_index = multi_episode_data_index["to"][-1]

        self.episode_data_index = {
            "from": torch.cat([dataset["from"] for dataset in episode_data_index]),
            "to": torch.cat([dataset["to"] for dataset in episode_data_index]),
        }

    @staticmethod
    def _past_window_deltas(
        past_window_frames: int,
        past_window_stride: int,
        global_sample_stride: int,
        fps: float,
    ) -> list:
        """PREPENDED image-key deltas for the causal past window; ``[]`` when off.

        K frames including NOW: only the K-1 strictly-past offsets are prepended —
        the NOW frame is the main window's own frame 0 (delta 0), so the fetched
        window is ``[past_0 .. past_{K-2} | main_0 .. main_{T-1}]`` and the past
        window = frames ``[:K]`` (oldest → NOW), main window = frames ``[K-1:]``.
        """
        if past_window_frames <= 0:
            return []
        return [
            (-(past_window_frames - 1 - i) * past_window_stride * global_sample_stride)
            / fps
            for i in range(past_window_frames - 1)
        ]

    def _split_past_window(self, lerobot_sample) -> Optional[Dict[str, Any]]:
        """Split the prepended past frames off each image key; ``None`` when off.

        Mutates ``lerobot_sample`` so every downstream consumer (pad masks, the
        processor's ``num_obs_steps`` assertion, ``pixel_values`` assembly, the
        9-frame subsample) sees exactly the knob-off window, and returns
        ``{"past_images": {key: uint8 [K,C,H,W] oldest→NOW}, "past_image_is_pad": [K]}``
        (re-attached to the sample AFTER the processor runs — ``preprocess``
        builds a fresh dict and would drop unknown keys).
        """
        if self.past_window_frames <= 0:
            return None
        p = self.past_window_frames - 1  # number of prepended (strictly past) frames
        past_images: Dict[str, torch.Tensor] = {}
        past_is_pad: Optional[torch.Tensor] = None
        for meta in self.image_meta:
            lerobot_key = meta["lerobot_key"]
            full = lerobot_sample[lerobot_key]
            if full.ndim == 3:  # time dim lost when the window is a single frame
                full = full.unsqueeze(0)
            past_images[meta["key"]] = (full[: p + 1] * 255).to(
                torch.uint8
            )  # incl. NOW (uint8, like _get_image)
            lerobot_sample[lerobot_key] = full[p:]
            pad_key = f"{lerobot_key}_is_pad"
            if pad_key in lerobot_sample:
                mask = lerobot_sample[pad_key]
                if past_is_pad is None:
                    past_is_pad = mask[: p + 1].clone()
                lerobot_sample[pad_key] = mask[p:]
        if past_is_pad is None:
            raise KeyError(
                "past window split found no `*_is_pad` mask for the image keys."
            )
        return {"past_images": past_images, "past_image_is_pad": past_is_pad}

    def _get_action(self, meta, lerobot_sample) -> torch.Tensor:
        key, lerobot_key, raw_shape = (
            meta["key"],
            meta["lerobot_key"],
            meta["raw_shape"],
        )
        action: torch.Tensor = lerobot_sample[lerobot_key]  # [T, action_dim]
        if action.ndim == 1:  # for shape of 1, like gripper
            action = action.unsqueeze(-1)
        assert action.shape[-1] == raw_shape, (
            f"Action '{key}' shape {action.shape[-1]} mismatch with meta {raw_shape}."
        )
        return action

    def _get_state(self, meta, lerobot_sample) -> torch.Tensor:
        key, lerobot_key, raw_shape = (
            meta["key"],
            meta["lerobot_key"],
            meta["raw_shape"],
        )
        state: torch.Tensor = lerobot_sample[lerobot_key]
        if state.ndim == 1:  # for shape of 1, like gripper
            state = state.unsqueeze(-1)
        # state = state[..., :-1, :]  # use state_{t} as observation_t
        assert state.shape[-1] == raw_shape, (
            f"State '{key}' shape {state.shape[-1]} mismatch with meta {raw_shape}."
        )
        return state

    def _get_image(self, meta, lerobot_sample) -> torch.Tensor:
        lerobot_key = meta["lerobot_key"]
        image: torch.Tensor = lerobot_sample[lerobot_key]
        if image.ndim == 3:  # time dim will lost when obs_size is 1
            image = image.unsqueeze(0)
        image = (image * 255).to(torch.uint8)  # (1, 3, H, W)
        # For config simplication
        # assert image.shape[1:] == raw_shape, f"Image '{key}' shape {image.shape[1:]} mismatch with {raw_shape}."
        return image

    def _split_lerobot_sample(self, lerobot_sample) -> Dict[str, Any]:
        return lerobot_sample

    def _get_episode_data(self, episode_idx):
        lerobot_sample = self.multi_dataset.get_episode_data(episode_idx)
        lerobot_sample = self._split_lerobot_sample(lerobot_sample)
        state, action = {}, {}
        for meta in self.state_meta:
            s = self._get_state(meta, lerobot_sample)
            state[meta["key"]] = s.unsqueeze(1).float()
        for meta in self.action_meta:
            a = self._get_action(meta, lerobot_sample)
            a = sliding_window_with_replication(a, self.action_size)
            action[meta["key"]] = a.float()
        return {"action": action, "state": state}

    def _set_return_images(self, flag: bool):
        self.return_images = flag
        self.multi_dataset.set_during_training(flag)

    def enable_native_teacher_images(self, frame_indices: List[int]) -> None:
        """Preserve selected raw per-camera RGB frames through preprocessing.

        This opt-in seam is used only by frozen training teachers. The ordinary
        policy ``pixel_values`` payload is untouched.
        """
        indices = tuple(int(index) for index in frame_indices)
        if not indices:
            raise ValueError("Native teacher images require at least one frame index.")
        if len(indices) != len(set(indices)):
            raise ValueError(
                f"Native teacher frame indices must be unique, got {indices}."
            )
        if any(index < 0 or index >= self.obs_size for index in indices):
            raise ValueError(
                "Native teacher frame indices must lie inside the observation "
                f"window [0,{self.obs_size}), got {indices}."
            )
        self._native_teacher_image_indices = indices

    def enable_native_teacher_only_images(self, frame_indices: List[int]) -> None:
        """Decode only native-teacher outputs while keeping the full query window.

        This is a private training seam for the frozen-VAE cache path. The
        underlying decoder still receives and validates every original
        timestamp; it returns only the requested positions after nearest-frame
        matching, so action/state sampling and frame identity stay unchanged.
        """
        self.enable_native_teacher_images(frame_indices)
        setter = getattr(self.multi_dataset, "set_video_query_output_indices", None)
        if setter is None:
            raise TypeError(
                "Native-teacher-only loading requires selective video query support."
            )
        setter(frame_indices)
        self._native_teacher_images_are_selected = True

    def _native_teacher_images(
        self, images: Dict[str, torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Stack selected unprocessed camera frames as ``[N,F,C,H,W]`` uint8."""
        if self._native_teacher_image_indices is None:
            return None
        index = torch.as_tensor(
            self._native_teacher_image_indices,
            dtype=torch.long,
        )
        cameras = []
        for meta in self.image_meta:
            image = images[meta["key"]]
            if image.ndim != 4:
                raise ValueError(
                    "Native teacher source expects camera images [T,C,H,W], got "
                    f"{tuple(image.shape)} for {meta['key']!r}."
                )
            if getattr(self, "_native_teacher_images_are_selected", False):
                if int(image.shape[0]) != len(self._native_teacher_image_indices):
                    raise ValueError(
                        "Selective native teacher decode returned the wrong number "
                        f"of frames: {tuple(image.shape)} for "
                        f"{self._native_teacher_image_indices}."
                    )
                cameras.append(image)
            else:
                cameras.append(image.index_select(0, index))
        try:
            return torch.stack(cameras, dim=0)
        except RuntimeError as exc:
            shapes = [tuple(camera.shape) for camera in cameras]
            raise ValueError(
                "Native per-camera teacher frames must share one raw shape; "
                f"got {shapes}."
            ) from exc

    def __len__(self):
        return self.multi_dataset.num_frames

    def _get_additional_data(self, sample, lerobot_sample):
        images = sample["images"]
        if not images:
            # Exact native-target cache reads deliberately omit every RGB tensor.
            # Do not let the optional native-teacher side channel reintroduce an
            # image-key dependency (or leave a stale payload behind) on that path.
            self._native_teacher_payload = None
            return sample
        native_teacher_images = self._native_teacher_images(images)
        if native_teacher_images is not None:
            self._native_teacher_payload = (
                int(sample["idx"]),
                native_teacher_images,
            )
        return sample

    def pop_native_teacher_images(self) -> tuple[int, torch.Tensor]:
        """Return and clear the raw-camera payload captured for the last sample."""
        payload = self._native_teacher_payload
        self._native_teacher_payload = None
        if payload is None:
            raise RuntimeError(
                "Native teacher images were requested but no raw-camera payload "
                "was captured for the returned sample."
            )
        return payload

    # fmt: off
    def __getitem__(self, idx):
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds {len(self)}.")

        # Legacy mode retries with random indices; strict mode fails immediately.
        sample_idx = idx
        attempt = 0
        last_exception: Optional[Exception] = None
        while attempt < MAX_GETITEM_ATTEMPT:
            try:
                lerobot_sample = self.multi_dataset[sample_idx]
                lerobot_sample = self._split_lerobot_sample(lerobot_sample)
                break
            except Exception as err:
                if getattr(self, "strict_loading", False):
                    raise RuntimeError(
                        f"Failed to load sample at index {idx}: {err}"
                    ) from err
                attempt += 1
                last_exception = err
                logger.warning(
                    f"Error loading sample {sample_idx} (attempt {attempt}). "
                    "Retrying with a random index. "
                    f"Error: {err}"
                )
                sample_idx = np.random.randint(len(self))
                print(traceback.format_exc())
        else:
            raise RuntimeError(
                f"Failed to load a valid sample after {MAX_GETITEM_ATTEMPT} attempts "
                f"for index {idx}."
            ) from last_exception

        # Causal past window: split the prepended past frames off the image keys
        # BEFORE anything reads them — downstream sees the knob-off window byte-for-byte.
        past_payload = self._split_past_window(lerobot_sample)

        # Get data from lerobot, organized in nested dict
        sample = {
            "idx": sample_idx,
            "task": lerobot_sample["task"],
            "action": {},
            "state": {},
            "images": {},
        }
        for meta in self.state_meta:
            sample["state"][meta["key"]] = self._get_state(meta, lerobot_sample)

        for meta in self.action_meta:
            sample["action"][meta["key"]] = self._get_action(meta, lerobot_sample)

        for meta in self.image_meta:
            sample["images"][meta["key"]] = self._get_image(meta, lerobot_sample)

        sample["action_is_pad"] = lerobot_sample[f"{self.action_meta[0]['lerobot_key']}_is_pad"]
        sample["state_is_pad"] = lerobot_sample[f"{self.state_meta[0]['lerobot_key']}_is_pad"]
        sample["image_is_pad"] = lerobot_sample[f"{self.image_meta[0]['lerobot_key']}_is_pad"]

        sample = self._get_additional_data(sample, lerobot_sample)

        for key in lerobot_sample:
            if key not in sample and "observation" not in key and "action" not in key:
                sample[key] = lerobot_sample[key]

        # Preprocess the sample using the processor
        # for quick data loading
        if self.processor is not None:
            sample = self.processor.preprocess(sample)

        # Re-attach the past window AFTER the processor (preprocess builds a fresh
        # dict; these keys ride alongside it untouched).
        if past_payload is not None:
            sample.update(past_payload)

        return sample
    # fmt: on

    def get_without_images(self, idx):
        """Load one sample with the same strict/retry policy, omitting video decode."""
        if getattr(self, "return_images", True):
            raise RuntimeError(
                "get_without_images() requires _set_return_images(False) first."
            )
        if self.past_window_frames > 0:
            raise ValueError(
                "Image-free loading is incompatible with a causal past window."
            )

        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds {len(self)}.")

        sample_idx = idx
        attempt = 0
        last_exception: Optional[Exception] = None
        while attempt < MAX_GETITEM_ATTEMPT:
            try:
                lerobot_sample = self.multi_dataset[sample_idx]
                lerobot_sample = self._split_lerobot_sample(lerobot_sample)
                break
            except Exception as err:
                if getattr(self, "strict_loading", False):
                    raise RuntimeError(
                        f"Failed to load image-free sample at index {idx}: {err}"
                    ) from err
                attempt += 1
                last_exception = err
                logger.warning(
                    f"Error loading image-free sample {sample_idx} (attempt {attempt}). "
                    "Retrying with a random index. "
                    f"Error: {err}"
                )
                sample_idx = np.random.randint(len(self))
                print(traceback.format_exc())
        else:
            raise RuntimeError(
                f"Failed to load a valid image-free sample after "
                f"{MAX_GETITEM_ATTEMPT} attempts for index {idx}."
            ) from last_exception

        sample = {
            "idx": sample_idx,
            "task": lerobot_sample["task"],
            "action": {},
            "state": {},
            "images": {},
        }
        for meta in self.state_meta:
            sample["state"][meta["key"]] = self._get_state(meta, lerobot_sample)
        for meta in self.action_meta:
            sample["action"][meta["key"]] = self._get_action(meta, lerobot_sample)

        sample["action_is_pad"] = lerobot_sample[
            f"{self.action_meta[0]['lerobot_key']}_is_pad"
        ]
        sample["state_is_pad"] = lerobot_sample[
            f"{self.state_meta[0]['lerobot_key']}_is_pad"
        ]
        sample["image_is_pad"] = lerobot_sample[
            f"{self.image_meta[0]['lerobot_key']}_is_pad"
        ]
        sample = self._get_additional_data(sample, lerobot_sample)

        for key in lerobot_sample:
            if key not in sample and "observation" not in key and "action" not in key:
                sample[key] = lerobot_sample[key]

        if self.processor is not None:
            preprocess = getattr(self.processor, "preprocess_without_images", None)
            if preprocess is None:
                raise TypeError(
                    "Image-free loading requires processor.preprocess_without_images()."
                )
            sample = preprocess(sample)
        return sample

    def get_with_native_teacher_images(self, idx):
        """Load metadata plus selected raw teacher RGB, omitting policy RGB."""
        if not getattr(self, "_native_teacher_images_are_selected", False):
            raise RuntimeError(
                "get_with_native_teacher_images() requires "
                "enable_native_teacher_only_images() first."
            )
        if self.past_window_frames > 0:
            raise ValueError(
                "Native-teacher-only loading is incompatible with a causal past window."
            )
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds {len(self)}.")

        sample_idx = idx
        attempt = 0
        last_exception: Optional[Exception] = None
        while attempt < MAX_GETITEM_ATTEMPT:
            try:
                lerobot_sample = self.multi_dataset[sample_idx]
                lerobot_sample = self._split_lerobot_sample(lerobot_sample)
                break
            except Exception as err:
                if getattr(self, "strict_loading", False):
                    raise RuntimeError(
                        f"Failed to load native-teacher-only sample at index {idx}: {err}"
                    ) from err
                attempt += 1
                last_exception = err
                logger.warning(
                    f"Error loading native-teacher-only sample {sample_idx} "
                    f"(attempt {attempt}). Retrying with a random index. Error: {err}"
                )
                sample_idx = np.random.randint(len(self))
                print(traceback.format_exc())
        else:
            raise RuntimeError(
                "Failed to load a valid native-teacher-only sample after "
                f"{MAX_GETITEM_ATTEMPT} attempts for index {idx}."
            ) from last_exception

        sample = {
            "idx": sample_idx,
            "task": lerobot_sample["task"],
            "action": {},
            "state": {},
            "images": {},
        }
        for meta in self.state_meta:
            sample["state"][meta["key"]] = self._get_state(meta, lerobot_sample)
        for meta in self.action_meta:
            sample["action"][meta["key"]] = self._get_action(meta, lerobot_sample)
        for meta in self.image_meta:
            sample["images"][meta["key"]] = self._get_image(
                meta, lerobot_sample
            )

        sample["action_is_pad"] = lerobot_sample[
            f"{self.action_meta[0]['lerobot_key']}_is_pad"
        ]
        sample["state_is_pad"] = lerobot_sample[
            f"{self.state_meta[0]['lerobot_key']}_is_pad"
        ]
        sample["image_is_pad"] = lerobot_sample[
            f"{self.image_meta[0]['lerobot_key']}_is_pad"
        ]
        sample = self._get_additional_data(sample, lerobot_sample)
        sample["images"] = {}

        for key in lerobot_sample:
            if key not in sample and "observation" not in key and "action" not in key:
                sample[key] = lerobot_sample[key]

        if self.processor is not None:
            preprocess = getattr(self.processor, "preprocess_without_images", None)
            if preprocess is None:
                raise TypeError(
                    "Native-teacher-only loading requires "
                    "processor.preprocess_without_images()."
                )
            sample = preprocess(sample)
        return sample

    def set_processor(self, processor: BaseProcessor):
        """Set processor instance from external initialization."""
        self.processor = processor
        if self.is_training_set:
            self.processor.train()
        else:
            self.processor.eval()
        return self

    def get_dataset_stats(self, preprocessor: BaseProcessor):
        state_min = DefaultDict(list)
        state_max = DefaultDict(list)
        state_mean = DefaultDict(list)
        state_var = DefaultDict(list)
        state_q01 = DefaultDict(list)
        state_q99 = DefaultDict(list)

        action_min = DefaultDict(list)
        action_max = DefaultDict(list)
        action_mean = DefaultDict(list)
        action_var = DefaultDict(list)
        action_q01 = DefaultDict(list)
        action_q99 = DefaultDict(list)

        episodes_num = self.multi_dataset.num_episodes

        def process_episode(episode_idx):
            batch = self._get_episode_data(episode_idx)
            batch = preprocessor.action_state_transform(batch)
            return batch

        multi_thread = True
        if not multi_thread:
            for episode_idx in tqdm(
                range(episodes_num), desc="Iterating dataset to get normalization"
            ):
                batch = process_episode(episode_idx)
                for meta in self.state_meta:
                    key = meta["key"]
                    cur_state: torch.Tensor = batch["state"][key]  # (B, T, dim)
                    state_min[key].append(cur_state.amin(0))
                    state_max[key].append(cur_state.amax(0))
                    state_mean[key].append(cur_state.mean(0))
                    state_var[key].append(cur_state.var(0))
                    state_q01[key].append(
                        torch.quantile(cur_state, 0.01, dim=0, keepdim=False)
                    )
                    state_q99[key].append(
                        torch.quantile(cur_state, 0.99, dim=0, keepdim=False)
                    )
                for meta in self.action_meta:
                    key = meta["key"]
                    cur_action: torch.Tensor = batch["action"][key]  # (B, T, dim)
                    action_min[key].append(cur_action.amin(0))
                    action_max[key].append(cur_action.amax(0))
                    action_mean[key].append(cur_action.mean(0))
                    action_var[key].append(cur_action.var(0))
                    action_q01[key].append(
                        torch.quantile(cur_action, 0.01, dim=0, keepdim=False)
                    )
                    action_q99[key].append(
                        torch.quantile(cur_action, 0.99, dim=0, keepdim=False)
                    )

        else:
            with ThreadPoolExecutor() as executor:
                futures = [
                    executor.submit(process_episode, num) for num in range(episodes_num)
                ]

                for future in tqdm(
                    as_completed(futures),
                    total=episodes_num,
                    desc="Iterating dataset to get normalization",
                ):
                    try:
                        batch = future.result()
                        for meta in self.state_meta:
                            key = meta["key"]
                            cur_state: torch.Tensor = batch["state"][key]  # (B, T, dim)
                            state_min[key].append(cur_state.amin(0))
                            state_max[key].append(cur_state.amax(0))
                            state_mean[key].append(cur_state.mean(0))
                            state_var[key].append(cur_state.var(0))
                            state_q01[key].append(
                                torch.quantile(cur_state, 0.01, dim=0, keepdim=False)
                            )
                            state_q99[key].append(
                                torch.quantile(cur_state, 0.99, dim=0, keepdim=False)
                            )

                        for meta in self.action_meta:
                            key = meta["key"]
                            cur_action: torch.Tensor = batch["action"][
                                key
                            ]  # (B, T, dim)
                            action_min[key].append(cur_action.amin(0))
                            action_max[key].append(cur_action.amax(0))
                            action_mean[key].append(cur_action.mean(0))
                            action_var[key].append(cur_action.var(0))
                            action_q01[key].append(
                                torch.quantile(cur_action, 0.01, dim=0, keepdim=False)
                            )
                            action_q99[key].append(
                                torch.quantile(cur_action, 0.99, dim=0, keepdim=False)
                            )

                    except Exception as e:
                        logger.error(f"Error processing episode: {e}")
                        print(traceback.format_exc())
                        raise e

        # assume that each minibatch has equal number of samples
        def get_mean_std(means, vars):
            means = torch.stack(means)
            vars = torch.stack(vars)
            stepwise_mean = means.mean(0)
            stepwise_std = (vars + (means - stepwise_mean) ** 2).mean(0).sqrt()
            global_mean = means.mean((0, 1))
            global_std = (vars + (means - global_mean) ** 2).mean((0, 1)).sqrt()
            return stepwise_mean, stepwise_std, global_mean, global_std

        stats = {
            "state": DefaultDict(dict),
            "action": DefaultDict(dict),
            "num_episodes": episodes_num,
            "num_transition": self.multi_dataset.num_frames,
        }
        for meta in self.state_meta:
            key = meta["key"]
            stats["state"][key]["stepwise_min"] = torch.stack(state_min[key]).amin(0)
            stats["state"][key]["stepwise_max"] = torch.stack(state_max[key]).amax(0)
            stats["state"][key]["global_min"] = stats["state"][key][
                "stepwise_min"
            ].amin(0)
            stats["state"][key]["global_max"] = stats["state"][key][
                "stepwise_max"
            ].amax(0)
            stats["state"][key]["stepwise_q01"] = torch.stack(state_q01[key]).amin(0)
            stats["state"][key]["stepwise_q99"] = torch.stack(state_q99[key]).amax(0)
            stats["state"][key]["global_q01"] = stats["state"][key][
                "stepwise_q01"
            ].amin(0)
            stats["state"][key]["global_q99"] = stats["state"][key][
                "stepwise_q99"
            ].amax(0)
            (
                stats["state"][key]["stepwise_mean"],
                stats["state"][key]["stepwise_std"],
                stats["state"][key]["global_mean"],
                stats["state"][key]["global_std"],
            ) = get_mean_std(state_mean[key], state_var[key])

        for meta in self.action_meta:
            key = meta["key"]
            stats["action"][key]["stepwise_min"] = torch.stack(action_min[key]).amin(0)
            stats["action"][key]["stepwise_max"] = torch.stack(action_max[key]).amax(0)
            stats["action"][key]["global_min"] = stats["action"][key][
                "stepwise_min"
            ].amin(0)
            stats["action"][key]["global_max"] = stats["action"][key][
                "stepwise_max"
            ].amax(0)
            stats["action"][key]["stepwise_q01"] = torch.stack(action_q01[key]).amin(0)
            stats["action"][key]["stepwise_q99"] = torch.stack(action_q99[key]).amax(0)
            stats["action"][key]["global_q01"] = stats["action"][key][
                "stepwise_q01"
            ].amin(0)
            stats["action"][key]["global_q99"] = stats["action"][key][
                "stepwise_q99"
            ].amax(0)
            (
                stats["action"][key]["stepwise_mean"],
                stats["action"][key]["stepwise_std"],
                stats["action"][key]["global_mean"],
                stats["action"][key]["global_std"],
            ) = get_mean_std(action_mean[key], action_var[key])

        return stats


def sliding_window_with_replication(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Construct a sliding-window tensor from the input tensor x (shape: [N, D]).
    The output shape is [N, window_size, D].

    For each starting index i:
        out[i, j, :] =
            x[i + j, :]      if i + j < N
            x[-1, :]         otherwise (replicate the last row when out of bounds)

    Args:
        x (torch.Tensor): Input tensor of shape [N, D]
        window_size (int): Size of the sliding window

    Returns:
        torch.Tensor: Tensor of shape [N, window_size, D]
    """
    assert x.dim() == 2
    assert window_size > 0

    N, D = x.shape

    # shape [N, window_size]
    # indices[i, j] = i + j
    i_indices = torch.arange(N).unsqueeze(1)  # [N, 1]
    j_indices = torch.arange(window_size).unsqueeze(0)  # [1, window_size]
    indices = i_indices + j_indices  # [N, window_size]

    # N-1
    # torch.clamp  [0, N-1]
    clamped_indices = torch.clamp(indices, min=0, max=N - 1)

    # clamped_indices [N, window_size],x [N, D]
    # out[i, j, :] = x[clamped_indices[i, j], :]
    out = x[clamped_indices]  # [N, window_size, D]

    return out
