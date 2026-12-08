"""Regression tests for the public ``whisper_timestamped`` package API."""

from __future__ import annotations

import subprocess
import sys
import unittest


class TestTranscribePackageAttr(unittest.TestCase):
    def test_transcribe_remains_callable_after_submodule_import(self):
        """``from whisper_timestamped.transcribe import ...`` must not break
        ``import whisper_timestamped as whisper; whisper.transcribe(...)``.

        Lazy package exports collide with the ``transcribe`` submodule name;
        process_recordings imports the submodule first, then calls
        ``whisper.transcribe``.
        """
        script = (
            "import whisper_timestamped as whisper\n"
            "from whisper_timestamped.transcribe import write_csv, load_model\n"
            "assert callable(whisper.transcribe), ("
            "f'expected callable, got {type(whisper.transcribe)!r}')\n"
            "assert write_csv is not None and load_model is not None\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}",
        )
    ## END test_transcribe_remains_callable_after_submodule_import....


if __name__ == "__main__":
    unittest.main()
