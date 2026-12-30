from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_muse_regression import capture_modules, marker_prompts


class MuseRegressionPromptsTests(unittest.TestCase):
    def test_default_preserves_exact_original_reproduction(self):
        for lines in (160, 360, 520):
            expected = '\n'.join(f'Record {n:04d}: The validation marker is emerald.' for n in range(lines))
            expected += '\nWhat is the marker? Reply with one word.'
            self.assertEqual(marker_prompts(lines), [('swa-prompt', expected)])

    def test_growth_has_unique_ordered_records_and_expected_marker(self):
        prompts = marker_prompts(128, 8)
        self.assertEqual(len(prompts), 8)
        self.assertEqual([label for label, _ in prompts], ['swa-prompt']+['context-grow-'+str(n) for n in range(2, 9)])
        records = []
        for _, prompt in prompts:
            self.assertTrue(prompt.endswith('\nWhat is the marker? Reply with one word.'))
            self.assertEqual(prompt.count('The validation marker is emerald.'), 128)
            records.extend(prompt.splitlines()[:-1])
        self.assertEqual(records, [f'Record {n:04d}: The validation marker is emerald.' for n in range(1024)])

    def test_growth_and_line_counts_are_bounded(self):
        for lines, chunks in ((0, 1), (-1, 1), (10001, 1), (128, 0), (128, 9), (161, 2)):
            with self.subTest(lines=lines, chunks=chunks), self.assertRaises(ValueError):
                marker_prompts(lines, chunks)
        self.assertEqual(len(marker_prompts(160, 8)), 8)

    def test_module_capture_is_explicit_read_only_and_records_paths_and_bases(self):
        info = dict(pid=123,exe='C:/test/llama-server.exe',modules=[dict(name='ggml-hip.dll',path='C:/test/ggml-hip.dll',base_address='0x1000',size=4096)])
        with tempfile.TemporaryDirectory() as folder, patch('run_muse_regression.subprocess.run') as run:
            run.return_value.stdout=json.dumps(info)
            target=Path(folder)/'modules.json'
            self.assertEqual(capture_modules(info['exe'],target),info)
            self.assertEqual(json.loads(target.read_text('utf8')),info)
            args,kwargs=run.call_args
            self.assertEqual(args[0][0],'powershell.exe')
            self.assertIn('Get-Process',args[0][-1])
            self.assertEqual(kwargs['env']['MUSE_MODULE_EXE'],info['exe'])
            self.assertEqual(kwargs['timeout'],30)
            self.assertTrue(kwargs['check'])

    def test_empty_module_snapshot_is_not_reported_as_success(self):
        with tempfile.TemporaryDirectory() as folder, patch('run_muse_regression.subprocess.run') as run:
            run.return_value.stdout='{"pid":123,"modules":[]}'
            target=Path(folder)/'modules.json'
            with self.assertRaisesRegex(RuntimeError,'Empty native module'):
                capture_modules('C:/test/llama-server.exe',target)
            self.assertFalse(target.exists())
