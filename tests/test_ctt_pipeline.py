"""CPU CLI smoke: train/evaluate mixed inputs, then repair directly from NPZ."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

from dataset.ctt_archive import save_archive
from dataset.ctt_encode import encode
from dataset.ctt_parser import parse_ctt_text
from test_ctt_archive import CTT


def test_train_evaluate_checkpoint_and_repair_from_archive(tmp_path):
    root = Path(__file__).resolve().parents[1]
    archive = tmp_path / 'split.npz'
    save_archive(archive, [CTT, CTT.replace('example', 'second').replace('c2 teacher 2', 'c2 teacher 3')])
    raw = tmp_path / 'legacy.ctt'
    raw.write_text(CTT)
    encoded = tmp_path / 'legacy_encoded.npz'
    np.savez(encoded, **encode(parse_ctt_text(CTT)))
    checkpoint = tmp_path / 'model.pt'
    config = {
        'data': {'paths': [str(archive), str(encoded)], 'lecture_tag': 'none', 'eval': {'val': [str(archive)]}},
        'training': {'device': 'cpu', 'seed': 42, 'project': 'ctt-smoke', 'batch_size': 3,
                     'eval_batch_size': 1, 'steps': 2, 'lr': 0.001, 'log_every': 1, 'eval_every': 1,
                     'checkpoint': str(checkpoint), 'best_metric': ['val/hard_violations'],
                     'objectives': {k: {'weight': v} for k, v in
                                    {'h1': 100, 'h2': 100, 'h3a': 100, 'h3b': 100, 's1': 1, 's2': 5, 's3': 2, 's4': 1}.items()}},
        'model': {'hidden_size': 16, 'num_heads': 1, 'head_dim': 16, 'expansion': 1,
                  'l_layers': 1, 'h_cycles': 1, 'l_cycles': 1, 'sup_steps': 1},
    }
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(yaml.safe_dump(config))
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'WANDB_MODE': 'disabled',
           'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    trained = subprocess.run([sys.executable, 'pretrain_ctt.py', '--config', str(config_path)], cwd=root,
                             env=env, text=True, capture_output=True, timeout=90)
    assert trained.returncode == 0, trained.stdout + trained.stderr
    assert checkpoint.exists()
    assert '[val' in trained.stdout
    raw.unlink()  # Repair uses only the split archive, not legacy training files.
    repaired = subprocess.run([sys.executable, 'repair_ctt.py', '--config', str(config_path),
                               '--checkpoint', str(checkpoint), '--set', 'val', '--limit', '2',
                               '--batch-size', '1', '--jobs', '1', '--workers', '1', '--time-limit', '2'],
                              cwd=root, env=env, text=True, capture_output=True, timeout=90)
    assert repaired.returncode == 0, repaired.stdout + repaired.stderr
    assert '2 instances' in repaired.stdout
    assert 'cold feasible: 2/2' in repaired.stdout
