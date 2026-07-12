"""Tests for process-local speech engine loader caching."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import remote_speech


class LoadAsrEngineCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        remote_speech._load_asr_engine_cached.cache_clear()

    def tearDown(self) -> None:
        remote_speech._load_asr_engine_cached.cache_clear()

    def test_w2v_engine_is_cached(self) -> None:
        sentinel = object()
        with (
            patch.dict("os.environ", {"SNA_SPEECH_BACKEND": "local", "ASR_BACKEND": "w2v"}, clear=False),
            patch.object(remote_speech, "ASREngine", autospec=True, return_value=sentinel) as asr_ctor,
        ):
            first = remote_speech.load_asr_engine()
            second = remote_speech.load_asr_engine()

        self.assertIs(first, second)
        asr_ctor.assert_called_once_with()

    def test_changing_backend_invalidates_cache_key(self) -> None:
        w2v_engine = object()
        whisper_engine = object()
        with (
            patch.dict("os.environ", {"SNA_SPEECH_BACKEND": "local", "ASR_BACKEND": "w2v"}, clear=False),
            patch.object(remote_speech, "ASREngine", autospec=True, return_value=w2v_engine) as asr_ctor,
            patch.object(
                remote_speech,
                "WhisperEngine",
                autospec=True,
                return_value=whisper_engine,
            ) as whisper_ctor,
        ):
            first = remote_speech.load_asr_engine()
            with patch.dict("os.environ", {"SNA_SPEECH_BACKEND": "local", "ASR_BACKEND": "whisper"}, clear=False):
                second = remote_speech.load_asr_engine()

        self.assertIs(first, w2v_engine)
        self.assertIs(second, whisper_engine)
        asr_ctor.assert_called_once_with()
        whisper_ctor.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
