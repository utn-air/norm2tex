from webdataset import TarWriter
import os
import pickle
import uuid
import numpy as np


TAR_SAMPLE_KEYS = {"label", "tactiles.npy", "blank_tactile.npy", "__key__"}


class PickleWriter:
    def __init__(self, data_path, obj_name, tar_suffix='', max_samples_per_file=512):
        self.data_path = data_path
        self.obj_name = obj_name
        self.tar_suffix = tar_suffix
        self.max_samples_per_file = max_samples_per_file
        self.idx = 0
        self.output_path = os.path.join(data_path, f"pkl_{tar_suffix}/{obj_name}_{self.idx}.pkl")
        
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        self.samples = {}
        self.sample_len = 0
    
    def save_sample(self, sample):
        # if 5000 not in sample['partial_mesh_normalized.npy'].shape:
        #     # Skip samples with incorrect shape
        #     print("Skipping sample with incorrect shape:", sample['partial_mesh_normalized.npy'].shape)
        #     return
        for key, value in sample.items():
            if key not in self.samples:
                self.samples[key] = []
            self.samples[key].append(value)
        self.sample_len += 1
        if self.sample_len == self.max_samples_per_file:
            self.write_to_file()
    
    def write_to_file(self):
        for k,v in self.samples.items():
            if v and hasattr(v[0], 'shape'):
                self.samples[k] = np.vstack([v_.reshape(1, *v_.shape) for v_ in self.samples[k]])
        if os.path.exists(self.output_path):
            os.remove(self.output_path)
            print(f"WARNING: Overwriting existing file {self.output_path}")
        with open(self.output_path, 'ab') as f:
            pickle.dump(self.samples, f)
        self.samples = {}
        self.sample_len = 0
        self.idx += 1
        self.output_path = os.path.join(self.data_path, f"pkl_{self.tar_suffix}/{self.obj_name}_{self.idx}.pkl")

    def wrap_up(self):
        if len(self.samples) > 0:
            self.write_to_file()

class TarWriterWrapper:
    def __init__(self, data_path, obj_name, tar_suffix='', gb_limit=1):
        self.data_path = data_path
        self.obj_name = obj_name
        self.tar_suffix = tar_suffix
        self.gb_limit = gb_limit
        self.output_path = os.path.join(data_path, f"tars_{tar_suffix}", f"{obj_name}_0.tar")
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        self._open_sink()

        self.bytes_written = 0

    def _open_sink(self):
        """Open a local tar file without sending its path through WebDataset gopen."""
        self._tar_file = open(self.output_path, "wb")
        self.sink = TarWriter(self._tar_file)

    def _close_sink(self):
        self.sink.close()
        self._tar_file.close()
    
    def save_sample(self, sample):
        tar_sample = self.format_sample(sample)
        self.sink.write(tar_sample)
        self.count_nbytes(tar_sample)
        if self.bytes_written >= self.gb_limit * (1024 ** 3):
            self._close_sink()
            # Increment tar file index
            base, ext = os.path.splitext(self.output_path)
            parts = base.rsplit('_', 1)
            if len(parts) == 2 and parts[1].isdigit():
                index = int(parts[1]) + 1
                new_base = f"{parts[0]}_{index}"
            else:
                new_base = f"{base}_1"
            self.output_path = new_base + ext
            os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
            self._open_sink()
            self.bytes_written = 0

    def format_sample(self, sample):
        tar_sample = {}
        if "__key__" not in sample:
            tar_sample["__key__"] = uuid.uuid4().hex

        for key, value in sample.items():
            if key not in TAR_SAMPLE_KEYS:
                continue
            if isinstance(value, bool) or isinstance(value, int):
                value = np.array(value)
            tar_sample[key] = value

        assert "label" in tar_sample, f"Sample is missing 'label' key: {tar_sample.keys()}"
        assert "tactiles.npy" in tar_sample, f"Sample is missing 'tactiles.npy' key: {tar_sample.keys()}"
        assert "blank_tactile.npy" in tar_sample, f"Sample is missing 'blank_tactile.npy' key: {tar_sample.keys()}"
        return tar_sample
    
    def count_nbytes(self, sample):
        for k, v in sample.items():
            # Check dtype of every key
            if isinstance(v, bytes):
                self.bytes_written += len(v)
            elif isinstance(v, str):
                self.bytes_written += len(v.encode('utf-8'))
            elif hasattr(v, 'nbytes'):
                self.bytes_written += v.nbytes
            elif isinstance(v, float):
                self.bytes_written += 8  # Assuming float64
            elif isinstance(v, int):
                self.bytes_written += 4  # Assuming int32
            else:
                raise ValueError(f"Unsupported data type for key {k}: {type(v)}")
            
    def wrap_up(self):
        self._close_sink()
