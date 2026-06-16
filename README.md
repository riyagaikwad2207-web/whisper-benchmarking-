# 🎙️ Whisper Benchmarking & Evaluation

Benchmarks OpenAI Whisper (`tiny`, `base`, `small`) on 5 audio scenarios
and produces a JSON results file + Markdown comparison report.

---

## ⚙️ Setup

```bash
pip install -r requirements.txt
```

> First run downloads model weights automatically (~39MB tiny · 74MB base · 244MB small).

---

## 🚀 Usage

### Option A — Command-Line Script
```bash
# Use generated test samples (default)
python whisper_benchmark.py

# Use your own audio folder
python whisper_benchmark.py --audio-dir ./my_recordings

# Test specific models
python whisper_benchmark.py --models tiny base
```

### Option B — Jupyter Notebook
```bash
jupyter notebook whisper_benchmark_notebook.ipynb
```
Run all cells top to bottom. The last cell lets you transcribe your own file.

### Option C — Single File API
```python
import whisper, time, json

def transcribe_file(audio_path, model_name="base"):
    model = whisper.load_model(model_name)
    start = time.perf_counter()
    result = model.transcribe(audio_path, fp16=False)
    return {
        "transcript": result["text"].strip(),
        "processing_time": round(time.perf_counter() - start, 1)
    }

print(json.dumps(transcribe_file("interview.wav", "small"), indent=2))
```

---

## 📤 Output Format

```json
{
  "transcript": "I have worked with Python and FastAPI.",
  "processing_time": 4.1
}
```

---

## 📁 Deliverables

| File | Description |
|------|-------------|
| `whisper_benchmark.py` | CLI benchmark runner |
| `whisper_benchmark_notebook.ipynb` | Interactive Jupyter notebook |
| `benchmark_results.json` | Full results (generated on run) |
| `comparison_report.md` | Markdown comparison table (generated on run) |
| `test_audio/` | 5 synthetic test WAV files (generated on run) |

---

## 🧪 Test Scenarios

| Sample | Edge Case Covered |
|--------|-------------------|
| `sample_clean.wav` | Baseline clean speech |
| `sample_noisy.wav` | Background noise |
| `sample_long.wav` | Long recording (30s) |
| `sample_accent_sim.wav` | Accent variation |
| `sample_short.wav` | Short utterance (2s) |

---

## 📊 Model Guide

| Model | Size | Speed | Accuracy | Use Case |
|-------|------|-------|----------|----------|
| tiny | 39MB | ⚡⚡⚡ | ⭐⭐ | Prototyping |
| base | 74MB | ⚡⚡ | ⭐⭐⭐ | **Recommended** |
| small | 244MB | ⚡ | ⭐⭐⭐⭐ | Production |

**RTF (Real-Time Factor):** processing_time ÷ audio_duration.
RTF < 1.0 = faster than real-time ✅

---

## 💡 Tips

- For GPU acceleration, install `torch` with CUDA support and remove `fp16=False`
- Use `model_name="small"` in production for best accuracy
- Replace synthetic `.wav` files with real interview recordings for meaningful WER evaluation
