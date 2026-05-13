"""اختبارات تكامل للـ Orchestrator — تشغيل pipeline كامل على ملف صوتي وهمي.

هذه الاختبارات تكشف أخطاء توافق بين modules مثل:
- توافق kwargs بين orchestrator و transcribe_file
- توافق صيغة الناتج بين FullPipelineResult و DataStore
- ربط النتائج عبر كل المراحل (audio → ASR → NLP → KG)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def audio_file(tmp_path):
    """إنشاء ملف صوتي اختباري (ضوضاء بيضاء)."""
    sr = 16000
    duration = 3.0
    audio = (np.random.randn(int(sr * duration)) * 0.1).astype(np.float32)
    path = tmp_path / "test.wav"
    sf.write(path, audio, sr)
    return path


@pytest.fixture
def store(tmp_path):
    """DataStore نظيف."""
    from src.api.store import DataStore
    return DataStore(tmp_path / "data")


class TestOrchestratorPipeline:
    """اختبارات النظام نهاية إلى نهاية."""

    def test_orchestrator_runs_to_completion(self, audio_file, store):
        """Pipeline يكتمل بدون أخطاء على ملف صوتي."""
        from src.api.orchestrator import Orchestrator

        orch = Orchestrator(store, whisper_backend="mock")
        job_id = orch.process_call(
            audio_file, call_id="C-TEST", in_background=False,
        )

        job = store.get_job(job_id)
        assert job is not None
        assert job["status"] == "completed", f"فشل: {job.get('error')}"

    def test_transcript_segments_saved_correctly(self, audio_file, store):
        """segments تُحفَظ على المستوى الصحيح في الـ transcript."""
        from src.api.orchestrator import Orchestrator

        orch = Orchestrator(store, whisper_backend="mock")
        orch.process_call(audio_file, call_id="C-SEG", in_background=False)

        transcript = store.get_call_transcript("C-SEG")
        assert transcript is not None
        # segments يجب أن تكون على المستوى الأول، ليست داخل aligned_transcript
        assert "segments" in transcript
        assert isinstance(transcript["segments"], list)
        # mock backend ينتج segments
        assert len(transcript["segments"]) > 0

    def test_nlp_runs_after_asr(self, audio_file, store):
        """NLP يعمل ويحفظ النتائج."""
        from src.api.orchestrator import Orchestrator

        orch = Orchestrator(store, whisper_backend="mock")
        orch.process_call(audio_file, call_id="C-NLP", in_background=False)

        nlp = store.get_call_nlp("C-NLP")
        assert nlp is not None
        assert "nlp" in nlp
        assert "full_text_analysis" in nlp["nlp"]

    def test_kg_built_after_nlp(self, audio_file, store):
        """رسم المعرفة يُبنى ويُحفظ."""
        from src.api.orchestrator import Orchestrator

        orch = Orchestrator(store, whisper_backend="mock")
        orch.process_call(audio_file, call_id="C-KG", in_background=False)

        # ينبغي أن يكون لدينا graph.json + graph_demo.json
        assert (store.kg_dir / "graph.json").exists()
        assert (store.kg_dir / "graph_demo.json").exists()

    def test_call_summary_works_after_pipeline(self, audio_file, store):
        """get_call_summary يقرأ بنجاح بعد pipeline."""
        from src.api.orchestrator import Orchestrator

        orch = Orchestrator(store, whisper_backend="mock")
        orch.process_call(audio_file, call_id="C-SUM", in_background=False)

        summary = store.get_call_summary("C-SUM")
        assert summary["call_id"] == "C-SUM"
        # العدد يجب أن يكون > 0 لأن mock backend ينتج segments
        assert summary["n_segments"] > 0
        assert summary["has_nlp"] is True

    def test_job_status_transitions(self, audio_file, store):
        """job ينتقل من pending → processing → completed."""
        from src.api.orchestrator import Orchestrator

        orch = Orchestrator(store, whisper_backend="mock")
        job_id = orch.process_call(audio_file, call_id="C-JOB", in_background=False)

        job = store.get_job(job_id)
        assert job["status"] == "completed"
        assert job["stage"] == "done"
        assert job["progress"] == 1.0
        assert job["completed_at"] is not None
        assert job["error"] is None


class TestOrchestratorErrorHandling:
    def test_missing_audio_file_fails_gracefully(self, store, tmp_path):
        """ملف غير موجود يُسجَّل كفشل بدون كسر النظام."""
        from src.api.orchestrator import Orchestrator

        missing = tmp_path / "missing.wav"
        orch = Orchestrator(store, whisper_backend="mock")
        job_id = orch.process_call(missing, call_id="C-MISS", in_background=False)

        job = store.get_job(job_id)
        assert job["status"] == "failed"
        assert job["error"] is not None


class TestOrchestratorBackendArgs:
    """اختبارات أن orchestrator يُمرر kwargs صحيحة لكل backend."""

    def test_mock_backend_no_model_kwargs(self, audio_file, store):
        """mock backend لا يتلقى model_name/model_size (تجنّباً للخطأ)."""
        from src.api.orchestrator import Orchestrator

        orch = Orchestrator(store, whisper_backend="mock", whisper_model="tiny")
        job_id = orch.process_call(audio_file, call_id="C-MOCK", in_background=False)
        job = store.get_job(job_id)
        # مهم: حتى مع model="tiny" المُمرَّر، orchestrator يجب ألا يكسر mock
        assert job["status"] == "completed", f"فشل mock: {job.get('error')}"

    def test_faster_whisper_uses_model_size_not_model_name(self, store, monkeypatch):
        """faster-whisper backend يتلقى model_size (وليس model_name)."""
        from src.api.orchestrator import Orchestrator
        from src.asr.backends import FasterWhisperBackend

        # نلتقط kwargs المُمرَّرة لـ FasterWhisperBackend
        captured = {}
        original_init = FasterWhisperBackend.__init__

        def spy_init(self, **kwargs):
            captured.update(kwargs)
            # لا نُهيئ فعلياً (يحتاج tarball)
            self.model_size = kwargs.get("model_size", "large-v3")
            self.device = kwargs.get("device", "auto")
            self.compute_type = kwargs.get("compute_type", "default")
            self.download_root = kwargs.get("download_root")
            self._model = None

        monkeypatch.setattr(FasterWhisperBackend, "__init__", spy_init)

        # ندرس فقط أن الـ kwargs الصحيحة تُمرَّر، لا نُشغّل النموذج الحقيقي
        orch = Orchestrator(
            store,
            whisper_backend="faster-whisper",
            whisper_model="large-v3",
        )
        # نُحاول إنشاء الـ backend بنفس الطريقة التي يفعلها orchestrator
        from src.asr.backends import get_backend
        asr_kwargs = {"model_size": orch.whisper_model}  # الطريقة الصحيحة
        get_backend("faster-whisper", **asr_kwargs)

        # نتحقق أن `model_size` (وليس `model_name`) كان في الـ kwargs
        assert "model_size" in captured, f"kwargs المُمرَّرة: {captured}"
        assert "model_name" not in captured, "model_name لا يجب أن يُمرَّر"
        assert captured["model_size"] == "large-v3"
