#!/usr/bin/env python3
"""Exercise the storage guard on small isolated files, without starting inference."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import storage_budget as b


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_model(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'w') as package:
        package.writestr('model.usda', '#usda 1.0')
    return sha(path)


class StorageTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def test_reservation_and_concurrency_rejected_before_writing(self):
        output = self.root / 'unexpected'
        cmd = ['/usr/bin/touch', str(output)]
        with self.assertRaises(b.BudgetError):
            b.supervise(cmd, 10240, self.root)
        with b.exclusive(self.root), self.assertRaises(b.BudgetError):
            b.supervise(cmd, 0, self.root)
        self.assertFalse(output.exists())
        self.assertEqual(b.supervise([sys.executable, '-c', 'exit(7)'], 0, self.root), 7)

    def test_live_limit_stops_owned_command_and_leaves_evidence(self):
        output = self.root / 'partial'
        done = self.root / 'finished'
        command = [sys.executable, '-c',
                   f'import os,time;open({str(output)!r},"wb").write(os.urandom(2**20));'
                   f'time.sleep(5);open({str(done)!r},"w").close()']
        with patch.object(b, 'LIMIT', b.BUFFER + 512 * 1024), self.assertRaises(b.BudgetError):
            b.supervise(command, 0, self.root, interval=.05)
        self.assertTrue(output.exists())
        self.assertFalse(done.exists())

    def test_linked_inputs_count_once_and_symlinks_are_not_followed(self):
        source = self.root / 'data'
        source.write_bytes(os.urandom(1024 ** 2))
        before = b.usage(self.root)
        os.link(source, self.root / 'alias')
        (self.root / 'outside').symlink_to(Path.home(), target_is_directory=True)
        self.assertLess(b.usage(self.root) - before, 16384)

    def test_warm_store_is_shared_and_does_not_overwrite_existing_data(self):
        seed, store = self.root / 'seed', self.root / 'store'
        seed.mkdir()
        weight = seed / 'weight'
        weight.write_bytes(b'data')
        manifest = seed / 'runtime.json'
        manifest.write_text(json.dumps({'artifacts': [{'path': 'weight', 'byteCount': 4}]}))
        with patch.object(b, 'ROOT', self.root):
            self.assertTrue(b.seed_test_store(seed, store))
            target = store / sha(manifest) / 'weight'
            self.assertTrue(target.samefile(weight))
            replacement = store / 'new'
            replacement.write_bytes(b'changed')
            replacement.replace(target)
            self.assertFalse(b.seed_test_store(seed, store))
            self.assertEqual(weight.read_bytes(), b'data')
            self.assertEqual(target.read_bytes(), b'changed')
            manifest.write_text(json.dumps({'artifacts': [{'path': '../seed/weight', 'byteCount': 4}]}))
            with self.assertRaises(ValueError):
                b.seed_test_store(seed, store)
            self.assertFalse((store / sha(manifest)).exists())

    def test_verified_sample_keeps_reports_model_and_unrelated_files(self):
        job = self.root / 'job'
        model = job / 'bundle/model.usdz'
        expected = write_model(model)
        (self.root / 'manifest.json').write_text('{"jobID":"a"}')
        state = job / 'state.json'
        state.write_text('{"jobID":"a","status":"cancelled"}')
        manifest = model.parent / 'bundle.json'
        manifest.write_text(json.dumps({'artifacts': [{'path': 'model.usdz', 'sha256': expected}]}))
        intermediate = model.parent / 'geometry.npz'
        intermediate.write_bytes(b'cache')
        (job / 'keep.png').touch()
        with self.assertRaises(ValueError):
            b.retain_sample(self.root, sha)
        state.write_text('{"jobID":"a","status":"completed"}')
        with self.assertRaises(ValueError):
            b.retain_sample(self.root, lambda path: 'bad')
        self.assertTrue(intermediate.exists())
        (job / 'inputs').symlink_to(self.root)
        with self.assertRaises(ValueError):
            b.retain_sample(self.root, sha)
        (job / 'inputs').unlink()
        r = b.retain_sample(self.root, sha)
        self.assertEqual(sha(Path(r['finalUSDZ'])), expected)
        self.assertTrue(manifest.exists() and (job / 'keep.png').exists())
        self.assertFalse(intermediate.exists())

    def test_matrix_only_retires_new_case_after_export_and_source_checks(self):
        base = self.root / 'D03'
        final = base / 'generated/recovered.usdz'
        expected = write_model(final)
        source = self.root / 'original.jpg'
        source.write_bytes(b'photo')
        for folder in ('新项目.rebuild3d', '输入照片', 'generated/recovered.rebuild3d-result', 'export-audit/isolated'):
            (base / folder).mkdir(parents=True)
        manifest = base / '新项目.rebuild3d/project.json'
        manifest.write_text('{}')
        audit = base / 'export-audit/report.json'
        audit.write_text(json.dumps({'status': 'passed-artifact-validation', 'modelSHA256': expected}))
        with self.assertRaises(ValueError):
            b.retain_matrix_case(base, {source: 'bad'}, expected, sha)
        self.assertTrue(manifest.exists())
        record = b.retain_matrix_case(base, {source: sha(source)}, expected, sha)
        self.assertEqual(sha(final), expected)
        self.assertTrue(source.is_file() and audit.is_file())
        with zipfile.ZipFile(record['records']) as z:
            self.assertEqual(z.read('新项目.rebuild3d/project.json'), b'{}')
        self.assertFalse(manifest.exists())


if __name__ == '__main__':
    unittest.main()
