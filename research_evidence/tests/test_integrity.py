import copy
import gzip
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import audit

BASE = pathlib.Path(__file__).resolve().parents[1]
DATA = json.loads((BASE / 'evidence.json').read_text(encoding='utf-8'))
COUNT_KEYS = ('total', 'baseline', 'candidate', 'gained', 'lost')


def make_archive():
    def run(mode, flags):
        return {'mode': mode, 'seed': 5, 'records': [
            {'group': [{'passed': True}]},
            {'group': [{'passed': flag} for flag in flags]},
        ]}
    archive = {'records': [run('baseline', [True, False, True, False]),
                           run('combined', [False, True, True, True])],
               'independent': {'records': [run('combined', [False, False]),
                                           run('baseline', [True, False])]}}
    raw = gzip.compress(json.dumps(archive).encode('utf-8'), mtime=0)
    digest = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
    expected = {'cross-epoch-initial': dict(zip(COUNT_KEYS, (4, 2, 3, 2, 1))),
                'cross-epoch-independent': dict(zip(COUNT_KEYS, (2, 1, 0, 0, 1)))}
    return raw, digest, expected


class IntegrityTests(unittest.TestCase):
    def test_public_api_pairs_order_independent(self):
        baseline = {'a': True, 'b': False, 'c': False}
        candidate = {'c': True, 'a': False, 'b': False}
        self.assertEqual(audit.paired_counts(baseline, candidate),
                         dict(zip(COUNT_KEYS, (3, 1, 1, 1, 1))))
        for bad in (0, 1, None, 'true'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit.paired_counts({'a': False}, {'a': bad})

    def test_source_path_and_type(self):
        for path in ('/outside.md', 'x/../outside.md', r'x\outside.md', 'x.txt', 'x//y.md', 'x/./y.md', './x.md'):
            data = copy.deepcopy(DATA)
            data['sources'][0]['path'] = path
            with self.subTest(path=path), self.assertRaises(ValueError):
                audit.validate(data)
        data = copy.deepcopy(DATA)
        data['comparisons'][0]['evidence_kind'] = 'archive_recount'
        with self.assertRaises(ValueError):
            audit.validate(data)

    def test_valid_archive_recount(self):
        raw, digest, expected = make_archive()
        self.assertEqual(audit.recount_archive(raw, digest), expected)

    def test_cli_verified_archive_and_registry_disagreement(self):
        raw, digest, expected = make_archive()
        data = copy.deepcopy(DATA)
        next(s for s in data['sources'] if s['id'] == 'cross-epoch-archive')['blob'] = digest
        for row in data['comparisons']:
            if row['id'] in expected:
                row.update(expected[row['id']])
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            manifest = root / 'manifest.json'
            archive = root / 'archive.json.gz'
            archive.write_bytes(raw)
            command = [sys.executable, '-E', '-S', '-B', str(BASE / 'audit.py'),
                       str(manifest), '--archive', str(archive)]
            manifest.write_text(json.dumps(data), encoding='utf-8')
            result = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['archive_recount_verified'], expected)
            row = next(r for r in data['comparisons'] if r['id'] == 'cross-epoch-initial')
            row.update(candidate=1, gained=0, lost=1)
            manifest.write_text(json.dumps(data), encoding='utf-8')
            result = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('archive recount differs', result.stderr)
            self.assertEqual(result.stdout, '')
            self.assertNotIn('Traceback', result.stderr)

    def test_cli_malformed_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            malformed = root / 'manifest.json'
            command = [sys.executable, '-E', '-S', '-B', str(BASE / 'audit.py'), str(malformed)]
            for source in ('{', json.dumps(DATA)[:-1] + ', "schema_version": 1}',
                           json.dumps(DATA)[:-1] + ', "unknown": NaN}',
                           json.dumps(DATA)[:-1] + ', "unknown": 1e999}'):
                malformed.write_text(source, encoding='utf-8')
                result = subprocess.run(command, cwd=root, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn('audit error:', result.stderr)
                self.assertNotIn('Traceback', result.stderr)
                self.assertEqual(result.stdout, '')

    def test_metadata_and_metric_constraints(self):
        for key in ('method', 'checked_at'):
            data = copy.deepcopy(DATA)
            data['source_check'][key] = ' '
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.validate(data)
        data = copy.deepcopy(DATA)
        del data['comparisons'][0]['qualification']
        with self.assertRaises(ValueError):
            audit.validate(data)
        for metric in ('cpu_seconds', 'wall_seconds'):
            data = copy.deepcopy(DATA)
            row = next(r for r in data['observations'] if metric in r['metrics'])
            row['metrics'][metric] = -1
            with self.subTest(metric=metric), self.assertRaises(ValueError):
                audit.validate(data)

    def test_source_date_format_and_calendar(self):
        for invalid in ("not-a-date", "2026-02-30", "20261227", " 2026-12-27"):
            data = copy.deepcopy(DATA)
            data["source_check"]["checked_at"] = invalid
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                audit.validate(data)

    def test_blank_cost_metric_name(self):
        data = copy.deepcopy(DATA)
        data["comparisons"][0]["reported_cost"]["metric"] = "  "
        with self.assertRaises(ValueError):
            audit.validate(data)

    def test_sample_counts_nonnegative_integer(self):
        for key in ("samples", "inventory_tasks", "knowledge_tasks"):
            for invalid in (-1, 1.5, True, [1, 2]):
                data = copy.deepcopy(DATA)
                row = next(r for r in data["observations"] if key in r["metrics"])
                row["metrics"][key] = invalid
                with self.subTest(key=key, value=invalid), self.assertRaises(ValueError):
                    audit.validate(data)

    def test_error_metrics_nonnegative_scalar(self):
        for key in ("max_absolute_error_upper_bound", "candidate_nmse", "source_nrmse",
                    "penalty_nrmse", "zero_shot_nrmse"):
            for invalid in (-0.1, [1, 2]):
                data = copy.deepcopy(DATA)
                row = next(r for r in data["observations"] if key in r["metrics"])
                row["metrics"][key] = invalid
                with self.subTest(key=key, value=invalid), self.assertRaises(ValueError):
                    audit.validate(data)
        # Legitimate signed percentage values and missing optional metrics remain valid.
        audit.validate(DATA)

    def test_cross_record_id_duplicate(self):
        data = copy.deepcopy(DATA)
        data['observations'][0]['id'] = data['comparisons'][0]['id']
        with self.assertRaises(ValueError):
            audit.validate(data)


if __name__ == '__main__':
    unittest.main()
