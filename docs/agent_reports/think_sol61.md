1. **[Line 31](/home/leminhloc/projects/linear-c/scripts/queue.py:31): GPU workers can survive timeout cleanup.** If SIGTERM kills the parent but a worker ignores it, `proc.wait()` returns immediately and skips SIGKILL. The next job starts alongside the surviving worker. Reproduced.
   **Fix:** Check and terminate the entire process group before starting another job.

2. **[Line 51](/home/leminhloc/projects/linear-c/scripts/queue.py:51): Successful jobs can be marked as timed out.** A job finishes during the one-second sleep, but the deadline passes before the queue wakes. It checks the deadline without refreshing process status. Reproduced with a 0.1-second job and 0.5-second timeout.
   **Fix:** Poll again after sleeping and handle completion before checking deadlines.

3. **[Line 41](/home/leminhloc/projects/linear-c/scripts/queue.py:41): Ordinary arguments are silently rewritten.** A command such as `["python", "train.py", "--label", "python"]` receives the venv executable path as its label.
   **Fix:** Substitute `"python"` only in `cmd[0]`.

4. **[Line 79](/home/leminhloc/projects/linear-c/scripts/queue.py:79): Reused filenames overwrite archived jobs.** Submitting another `001.json` after the previous one finishes silently replaces `done/001.json` or `failed/001.json`, losing the earlier job record.
   **Fix:** Use unique archive filenames and prevent destination collisions.