import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import dictate_to_doc as d
import letter_editor
from state_store import MAX_ATTEMPTS, StateStore, dictation_key


SAMPLE_XML_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<root>
  <system_name>DSSPlayerProR5</system_name>
  <file_version>1.0</file_version>
  <dictation>
    <common_header>
      <author_id>{author_id}</author_id>
    </common_header>
    <created_date>2026-12-06T09:00:00.000</created_date>
    <dictation_status>
      <process>3</process>
      <status>{status}</status>
    </dictation_status>
    <guid>{guid}</guid>
    <job_number>9001</job_number>
    <linked_item>
      <path>
      </path>
      <name>
      </name>
    </linked_item>
    <optional_header>
      <comment>{patient_name}</comment>
    </optional_header>
    <transcription_completed>{completed}</transcription_completed>
    <work_type>LETTER</work_type>
  </dictation>
</root>
"""


def write_pair(folder, stem, *, guid="11111111-2222-3333-4444-555555555555",
               author_id="IAN", patient_name="Jane Citizen", status="0", completed=""):
    os.makedirs(folder, exist_ok=True)
    wav_path = os.path.join(folder, f"{stem}.wav")
    xml_path = os.path.join(folder, f"{stem}.wav.xml")
    with open(wav_path, "wb") as f:
        f.write(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    with open(xml_path, "w", encoding="utf-8") as f:
        f.write(
            SAMPLE_XML_TEMPLATE.format(
                author_id=author_id,
                status=status,
                guid=guid,
                patient_name=patient_name,
                completed=completed,
            )
        )
    return wav_path, xml_path


class FakeWhisper:
    def __init__(self, text="Dear Dr Smith, intraocular pressure is 14 in the right eye."):
        self.text = text
        self.calls = 0

    def transcribe(self, wav_path, beam_size=5, initial_prompt=""):
        self.calls += 1
        return [SimpleNamespace(text=self.text)], None


class TestDictationPipeline(unittest.TestCase):
    def test_discover_pairs_excludes_finished_and_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_pair(os.path.join(tmp, "Ian"), "IAN 0001", guid="GUID-1")
            write_pair(os.path.join(tmp, "Leisha"), "LEIS0001", guid="GUID-2", author_id="LEISHA")
            write_pair(os.path.join(tmp, "Other"), "OTHR0001", guid="GUID-3")
            write_pair(os.path.join(tmp, "Finished"), "IAN 0999", guid="GUID-FIN", status="3")
            write_pair(os.path.join(tmp, "Repository"), "REPO0001", guid="GUID-REPO")

            pairs = d.discover_pairs(tmp, exclude_dirs=("Finished", "Repository"))
            names = [os.path.basename(w) for w, _ in pairs]
            self.assertEqual(names, ["IAN 0001.wav", "LEIS0001.wav", "OTHR0001.wav"])

    def test_read_only_mode_never_modifies_or_moves_doctor_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = os.path.join(tmp, "Dictation Shared")
            out_dir = os.path.join(tmp, "Transcribed Dictations")
            db_path = os.path.join(tmp, "state.db")

            wav_path, xml_path = write_pair(os.path.join(in_dir, "Ian"), "IAN 0100", guid="GUID-RO-1")
            with open(wav_path, "rb") as f:
                wav_before = f.read()
            with open(xml_path, "rb") as f:
                xml_before = f.read()

            cfg = d.RuntimeConfig(
                input_dir=in_dir,
                output_dir=out_dir,
                archive_dir=os.path.join(tmp, "archive"),
                exclude_dirs=("Finished", "Repository"),
                read_only_inputs=True,
                link_document_in_xml=False,
                linked_document_base_path="",
                speech_to_text_model="large-v3",
                editor_model="gemma4:12b",
                edit_letter_with_ollama=False,
                poll_interval_seconds=5,
                state_db_path=db_path,
                log_filename="test.log",
                local_mode=True,
            )
            store = StateStore(db_path)
            whisper = FakeWhisper()

            processed = d.process_pair(
                wav_path, xml_path,
                config=cfg, state_store=store, whisper_engine=whisper,
                wait_fn=lambda _p: True,
            )
            self.assertTrue(processed)
            self.assertEqual(whisper.calls, 1)

            # Doctor's original files must remain in place and byte-for-byte identical.
            self.assertTrue(os.path.isfile(wav_path))
            self.assertTrue(os.path.isfile(xml_path))
            with open(wav_path, "rb") as f:
                self.assertEqual(f.read(), wav_before)
            with open(xml_path, "rb") as f:
                self.assertEqual(f.read(), xml_before)

            # Output letter + report created, mirroring subfolder and original filename.
            mirrored_dir = os.path.join(out_dir, "Ian")
            out_files = sorted(os.listdir(mirrored_dir))
            self.assertEqual(out_files, ["IAN 0100-report.txt", "IAN 0100.txt"])

            # Audit log row recorded in transcriptions table.
            history = store.recent_transcriptions()
            self.assertEqual(len(history), 1)
            row = history[0]
            self.assertTrue(row["dictation_key"].startswith("rec:IAN:2026-12-06T09:00:00.000:"))
            self.assertEqual(row["source_wav_path"], wav_path)
            self.assertEqual(row["source_filename"], "IAN 0100.wav")
            self.assertEqual(row["author_id"], "IAN")
            self.assertEqual(row["output_letter_path"], os.path.join(mirrored_dir, "IAN 0100.txt"))
            self.assertEqual(row["output_report_path"], os.path.join(mirrored_dir, "IAN 0100-report.txt"))
            self.assertEqual(row["output_filename"], "IAN 0100.txt")
            self.assertEqual(row["stt_model"], "large-v3")
            self.assertIsNotNone(row["transcribed_at"])

            # Second pass skips even if Olympus regenerates <guid> on the same recording!
            with open(xml_path, "r", encoding="utf-8") as f:
                xml_new_guid = f.read().replace("GUID-RO-1", "GUID-REGENERATED-999")
            with open(xml_path, "w", encoding="utf-8") as f:
                f.write(xml_new_guid)
            processed_again = d.process_pair(
                wav_path, xml_path,
                config=cfg, state_store=store, whisper_engine=whisper,
                wait_fn=lambda _p: True,
            )
            self.assertFalse(processed_again)
            self.assertEqual(whisper.calls, 1)

    def test_mirrored_output_never_overwrites_existing_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = os.path.join(tmp, "in")
            out_dir = os.path.join(tmp, "out")
            wav_path, _ = write_pair(os.path.join(in_dir, "Leisha"), "LEIS0001")
            os.makedirs(os.path.join(out_dir, "Leisha"), exist_ok=True)
            with open(os.path.join(out_dir, "Leisha", "LEIS0001.txt"), "w") as f:
                f.write("existing")

            target_dir, basename, txt_path, report_path = d.build_mirrored_output_paths(
                wav_path, in_dir, out_dir
            )
            self.assertEqual(target_dir, os.path.join(out_dir, "Leisha"))
            self.assertEqual(basename, "LEIS0001 (2)")
            self.assertTrue(txt_path.endswith("LEIS0001 (2).txt"))
            self.assertTrue(report_path.endswith("LEIS0001 (2)-report.txt"))

    def test_clean_comment_patient_name_strips_reception_notes(self):
        self.assertEqual(d.clean_comment_patient_name("Jane Citizen - Ian please check"), "Jane Citizen")
        self.assertEqual(d.clean_comment_patient_name("Jane Citizen"), "Jane Citizen")
        self.assertEqual(d.clean_comment_patient_name(""), "")

    def test_already_transcribed_xml_is_skipped_but_new_status_3_is_processed(self):
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = os.path.join(tmp, "in")
            out_dir = os.path.join(tmp, "out")
            db_path = os.path.join(tmp, "state.db")

            # New untouched Olympus dictation: process=0, status=3, completed="" -> MUST transcribe
            wav_new, xml_new = write_pair(in_dir, "NEW_DICT", guid="GUID-NEW-1", status="3", completed="")
            # Completed Olympus dictation: completed timestamp present -> MUST skip
            wav_done, xml_done = write_pair(in_dir, "DONE2", guid="GUID-DONE-2", status="3", completed="2026-12-06T09:10:00.000")

            cfg = d.RuntimeConfig(
                input_dir=in_dir, output_dir=out_dir, archive_dir=os.path.join(tmp, "arc"),
                exclude_dirs=("Finished", "Repository"), read_only_inputs=True,
                link_document_in_xml=False, linked_document_base_path="",
                speech_to_text_model="large-v3", editor_model="gemma4:12b",
                edit_letter_with_ollama=False, poll_interval_seconds=5,
                state_db_path=db_path, log_filename="test.log", local_mode=True,
            )
            store = StateStore(db_path)
            whisper = FakeWhisper()

            self.assertTrue(d.process_pair(wav_new, xml_new, config=cfg, state_store=store, whisper_engine=whisper, wait_fn=lambda _: True))
            self.assertFalse(d.process_pair(wav_done, xml_done, config=cfg, state_store=store, whisper_engine=whisper, wait_fn=lambda _: True))
            self.assertEqual(whisper.calls, 1)

    def test_state_store_stops_retrying_after_max_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(os.path.join(tmp, "state.db"))
            key = "GUID-BAD"
            for i in range(1, MAX_ATTEMPTS):
                self.assertFalse(store.should_skip(key))
                attempts = store.record_failure(key, "Ian/bad.wav", "IAN", "1", "corrupt")
                self.assertEqual(attempts, i)
            store.record_failure(key, "Ian/bad.wav", "IAN", "1", "corrupt")
            self.assertTrue(store.should_skip(key))

    def test_local_mode_forces_local_paths_and_read_only(self):
        cfg = d.load_runtime_config(local_mode=True)
        self.assertTrue(cfg.local_mode)
        self.assertTrue(cfg.read_only_inputs)
        self.assertEqual(cfg.input_dir, os.path.join(d.BASE_DIR, "inputs"))
        self.assertEqual(cfg.output_dir, os.path.join(d.BASE_DIR, "outputs"))
        self.assertEqual(cfg.state_db_path, os.path.join(d.BASE_DIR, "state-test.db"))

    def test_letter_editor_payload_uses_4096_ctx_and_think_false(self):
        fake_resp = MagicMock()
        fake_resp.json.return_value = {
            "message": {"content": "=== LETTER ===\nDear Dr Smith,\n\nTest letter body here.\n=== NOTES ===\nNone"}
        }
        with patch("letter_editor.requests.post", return_value=fake_resp) as mock_post:
            letter, notes = letter_editor.edit_letter(
                "Dear Dr Smith test letter body here",
                {"author_id": "IAN", "work_type": "LETTER"},
                "Jane Citizen",
                api_base_url="http://localhost:11434",
                model_name="gemma4:12b",
            )
        self.assertIn("Dear Dr Smith,", letter)
        self.assertEqual(notes, [])
        sent_payload = mock_post.call_args.kwargs["json"]
        self.assertEqual(sent_payload["think"], False)
        self.assertEqual(sent_payload["options"]["num_ctx"], 4096)

    def test_mlx_whisper_engine_maps_names_and_adapts_output(self):
        fake_mlx = MagicMock()
        fake_mlx.transcribe.return_value = {"text": " Intraocular pressure is 14."}

        engine = d.MlxWhisperEngine("large-v3-turbo", fake_mlx)
        self.assertEqual(engine.repo_id, "mlx-community/whisper-large-v3-turbo")

        segments, _ = engine.transcribe("/tmp/sample.wav", initial_prompt="Ophthalmology")
        self.assertEqual("".join(s.text for s in segments).strip(), "Intraocular pressure is 14.")
        fake_mlx.transcribe.assert_called_once_with(
            "/tmp/sample.wav",
            path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
            initial_prompt="Ophthalmology",
        )

    def test_link_dss_document_updates_only_empty_linked_item_preserving_bom_and_crlf(self):
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = os.path.join(tmp, "Dictation Shared")
            out_dir = os.path.join(tmp, "Transcribed Dictations")
            db_path = os.path.join(tmp, "state.db")

            wav_path, xml_path = write_pair(os.path.join(in_dir, "Ian"), "IAN 0500", guid="GUID-LINK-1")
            # Rewrite XML with UTF-8 BOM + CRLF just like Olympus DSS Player Pro R5
            with open(xml_path, "r", encoding="utf-8") as f:
                xml_str = f.read().replace("\n", "\r\n")
            original_bytes = b"\xef\xbb\xbf" + xml_str.encode("utf-8")
            with open(xml_path, "wb") as f:
                f.write(original_bytes)

            cfg = d.RuntimeConfig(
                input_dir=in_dir,
                output_dir=out_dir,
                archive_dir=os.path.join(tmp, "archive"),
                exclude_dirs=("Finished", "Repository"),
                read_only_inputs=True,
                link_document_in_xml=True,
                linked_document_base_path=r"\\192.168.0.32\Volume_1\Transcribed Dictations",
                speech_to_text_model="large-v3",
                editor_model="gemma4:12b",
                edit_letter_with_ollama=False,
                poll_interval_seconds=5,
                state_db_path=db_path,
                log_filename="test.log",
                local_mode=False,
            )
            store = StateStore(db_path)
            whisper = FakeWhisper()

            self.assertTrue(
                d.process_pair(
                    wav_path, xml_path,
                    config=cfg, state_store=store, whisper_engine=whisper,
                    wait_fn=lambda _: True,
                )
            )

            # Both original files still exist in place (never moved/deleted).
            self.assertTrue(os.path.isfile(wav_path))
            self.assertTrue(os.path.isfile(xml_path))

            with open(xml_path, "rb") as f:
                updated_bytes = f.read()

            # BOM and CRLF preserved; exact <path> and <name> populated.
            self.assertTrue(updated_bytes.startswith(b"\xef\xbb\xbf"))
            self.assertIn(b"\r\n", updated_bytes)
            import xml.etree.ElementTree as ET
            root = ET.fromstring(updated_bytes)
            self.assertEqual(
                root.findtext("./dictation/linked_item/path"),
                r"\\192.168.0.32\Volume_1\Transcribed Dictations\Ian",
            )
            self.assertEqual(
                root.findtext("./dictation/linked_item/name"),
                "IAN 0500.txt",
            )

            # Calling link_dss_document again refuses to overwrite an already-populated <linked_item>.
            self.assertFalse(
                d.link_dss_document(xml_path, r"\\other\path", "OTHER.txt")
            )
            with open(xml_path, "rb") as f:
                self.assertEqual(f.read(), updated_bytes)


if __name__ == "__main__":
    unittest.main()
