Qwen3 Math Reasoning
This project compares mathematical answers from Qwen3-8B using direct answering, the model's thinking mode, and an adaptive steering method. It records answer accuracy, output token use, and response time on MATH-500.

Files
Keep the Python files in the same directory so their imports work.

File	What it does
comparison.py	Main three-method runner. It saves per-question results and can resume completed question/method pairs.
adaptive.py	Candidate-aware steering controller. It can add one brief instruction when it detects a boxed candidate or repeated passage.
main_1.py	Baseline runner for No Think and Think only.
math_eval.py	Extracts the final boxed answer and checks text or simple numeric equivalence. It is not a full symbolic math checker.
summary.py	Creates charts from prepared CSV summary files.
Before running Adaptive: In comparison.py, set the adaptive import to from adaptive import adaptive_generate so it uses the adaptive.py included in this five-file set.

Adaptive steering is experimental. The code does not guarantee that it will improve accuracy or reduce token use.

Install requirements
Use Python 3.10 or newer. For the Hugging Face backend, install PyTorch, Transformers, Accelerate, and Datasets:

python -m pip install torch transformers accelerate datasets
Install a PyTorch build that matches your computer's CPU or GPU. The vLLM backend is optional and requires a compatible vLLM installation.

For summary.py, install:

python -m pip install numpy pandas matplotlib
By default, the runner downloads the test split from HuggingFaceH4/MATH-500 and the selected model if they are not already cached. A GPU is recommended for Qwen3-8B.

Run a small comparison
This example evaluates the first five problems. It still loads the model:

python comparison.py \
  --model Qwen/Qwen3-8B \
  --backend hf \
  --method all \
  --limit 5 \
  --max-new-tokens 4096 \
  --outdir comparison_smoke
For a full run, remove --limit 5 and choose an output budget. For example:

python comparison.py \
  --model Qwen/Qwen3-8B \
  --backend hf \
  --method all \
  --max-new-tokens 32768 \
  --outdir comparison_methods
--method can be all, no_think, think, adaptive, or a comma-separated selection such as no_think,think. Available backends are hf and vllm.

Resume a run
Rerun the same command with the same output directory and settings. The runner skips question/method pairs already saved in comparison_methods.jsonl. It checks config.json and stops if the settings differ. Use a new --outdir for a different model, token limit, method set, or sampling configuration.

Use your own JSONL data
Pass --data-file path/to/problems.jsonl. Each line must contain problem and answer; id or unique_id is recommended. level and subject are optional.

{"id":"example-1","problem":"What is 2 + 2?","answer":"4"}
Results
The three-method runner writes these files in the --outdir directory:

comparison_methods.jsonl: one result per question and method, including answer, correctness, token counts, and latency.
comparison_methods.txt: progress log and text summaries.
comparison_methods_summary.json: aggregate and paired summaries.
config.json: run settings used to protect resumability.
resume_runs.jsonl: run timestamps and source-file hashes.
Output token totals include generated text and injected steering text, but exclude the prompt. The answer checker is lightweight, so equivalent answers in unsupported forms may be marked incorrect.

Baseline-only runner
main_1.py runs only No Think and Think. It writes results.jsonl in its output directory:

python main_1.py \
  --model Qwen/Qwen3-8B \
  --backend hf \
  --method all \
  --limit 5 \
  --outdir baseline_smoke
Summary charts
Before running summary.py, edit its BASE_DIR setting to the directory containing all five prepared files:

overall_summary.csv
level_summary.csv
accuracy_comparison.csv
subject_summary.csv
per_question_results.csv
The script saves its charts in BASE_DIR/figures. It does not convert the JSONL results from comparison.py into these CSV files.
