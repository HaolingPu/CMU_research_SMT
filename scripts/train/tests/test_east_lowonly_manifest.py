import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np

TRAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAIN))
import build_east_lowonly_manifest as low


class SelectionTest(unittest.TestCase):
    def test_low_only_exact_size_and_determinism(self):
        valid = {(f"AUD{i:03}_0", band): {} for i in range(20) for band in ("low", "medium", "high")}
        selected = low.select_low(valid, 12, 42)
        self.assertEqual(selected, low.select_low(dict(reversed(list(valid.items()))), 12, 42))
        self.assertEqual(len(set(selected)), 12)
        self.assertTrue(all(key[1] == "low" for key in selected))
        with self.assertRaises(ValueError):
            low.select_low(valid, 21, 42)

    def test_multiplier_inclusive_and_reproducible(self):
        values = [low.per_id_multiplier(f"AUD{i:03}_0", 42) for i in range(1000)]
        self.assertEqual(set(values), set(range(1, 13)))
        self.assertEqual(values, [low.per_id_multiplier(f"AUD{i:03}_0", 42) for i in range(1000)])

    def test_no_clobber(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact"
            low.publish(path, b"original")
            low.publish(path, b"original")
            with self.assertRaises(ValueError):
                low.publish(path, b"replacement")
            self.assertEqual(path.read_bytes(), b"original")


@unittest.skipUnless(importlib.util.find_spec("soundfile"), "soundfile required for real WAV integration")
class IntegrationTest(unittest.TestCase):
    def test_full_build_resume_and_corrupt_audio_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            final = root / "final/recording"
            final.mkdir(parents=True)
            pool_rows, trajectories = [], []
            for number in range(8):
                utt = f"AUD{number:03}_0"
                clips = root / f"historical/low/AUD{number:03}/0/multiplier_1"
                clips.mkdir(parents=True)
                paths = []
                targets = ["a", "", "b", "c"]
                messages = [{"role": "system", "content": "historical prompt"}]
                for index in range(4):
                    path = clips / f"{index}.wav"
                    audio = np.arange(100 if index == 3 else 15360, dtype=np.int16)
                    with wave.open(str(path), "wb") as handle:
                        handle.setnchannels(1)
                        handle.setsampwidth(2)
                        handle.setframerate(16000)
                        handle.writeframes(audio.tobytes())
                    paths.append(str(path))
                    messages.extend([{"role": "user", "content": "<audio>"},
                                     {"role": "assistant", "content": "old"}])
                pool_rows.append({"audios": paths, "multiplier": 1, "messages": messages})
                trajectories.append({"utt_id": utt, "latency": "low", "target": targets})
            (final / "low_latency.jsonl").write_bytes(b"".join(low.encoded(r) for r in trajectories))
            pool = root / "pool.jsonl"
            pool.write_bytes(b"".join(low.encoded(r) for r in pool_rows))
            output, report = root / "new.jsonl", root / "report.json"
            command = [sys.executable, str(TRAIN / "build_east_lowonly_manifest.py"),
                       "--final-root", str(root / "final"), "--pool-manifest", str(pool),
                       "--audio-root", str(root / "new_audio"), "--output", str(output),
                       "--report", str(report), "--sample-size", "5", "--workers", "2"]
            subprocess.run(command, check=True, capture_output=True)
            result = json.loads(report.read_text())
            self.assertEqual(result["rows"], 5)
            self.assertTrue(result["waveforms_verified_sample_exact"])
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            for row in rows:
                self.assertEqual("".join(m["content"] for m in row["messages"] if m["role"] == "assistant"), "abc")
                self.assertEqual(len(row["messages"]), 1 + 2 * len(row["audios"]))
                self.assertEqual(row["messages"][0]["content"], "historical prompt")
            before = (output.read_bytes(), report.read_bytes(), Path(rows[0]["audios"][0]).stat().st_mtime_ns)
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(before, (output.read_bytes(), report.read_bytes(), Path(rows[0]["audios"][0]).stat().st_mtime_ns))
            bad = Path(rows[0]["audios"][0])
            bad.write_bytes(b"broken")
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual(output.read_bytes(), before[0])


if __name__ == "__main__":
    unittest.main()
