"""Small offline smoke suite, not a public benchmark. Never execute a generated answer."""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    category: str
    prompt: str
    expected: str
    structured: bool = False

    def assess(self, text):
        result = text.strip()
        exact = result == self.expected
        # Only remove paired display wrappers. Never search an explanation for a
        # matching number: the prompt itself may contain it.
        lines = result.splitlines()
        if len(lines) >= 3 and lines[0].startswith("```") and lines[-1] == "```":
            result = "\n".join(lines[1:-1]).strip()
        if not self.structured:
            for mark in ("**", "`"):
                if result.startswith(mark) and result.endswith(mark):
                    result = result[len(mark) : -len(mark)].strip()
            match = result == self.expected
        else:
            try:
                match = json.dumps(json.loads(result), sort_keys=True) == json.dumps(
                    json.loads(self.expected), sort_keys=True
                )
            except ValueError:
                match = False
        return dict(
            category=self.category, text=text, expected=self.expected, exact=exact, match=match
        )


TASKS = [
    Task("code", "只输出 Python 表达式的值，不要解释或加格式：len('Metal') * 3", "15"),
    Task("code", "Just the integer, no formatting: sum(range(2, 13, 3))", "26"),
    Task("code", "Only print the output of this Python code: print('inference'[1:6:2])", "nee"),
    Task("code", "Only output the integer printed by Python: print(19 // 4 + 19 % 4)", "7"),
    Task("code", "只给一个整数：Python 的 len(set([2, 3, 2, 3, 4, 7])) 是多少？", "4"),
    Task("code", "Give only the output, no quotes: print('ab' * 3 + 'z')", "abababz"),
    Task(
        "extract",
        "从日志提取发生错误的文件路径，只输出路径：INFO src/cache.py OK; ERROR src/io.py:88",
        "src/io.py",
    ),
    Task("extract", "Return only the tag from: build=72 tag=rc.3 sha=8badf00d", "rc.3"),
    Task("extract", "Extract just the last port: api=8110, scheduler=8120, decode=8231.", "8231"),
    Task("extract", "记录：A 排队，B 已完成，C 等待。只输出已完成请求的字母。", "B"),
    Task("extract", "Return only the characters between braces: x{Q4-R24}z", "Q4-R24"),
    Task("extract", "按原样输出下面字符串中斜杠后的部分，不要标点或解释：Metal/KazeBox", "KazeBox"),
    Task("json", "Output only a JSON array of the even numbers in [1, 4, 7, 8].", "[4,8]", True),
    Task(
        "json",
        'Return only compact JSON with path="src/io.py" and line=12 as an integer.',
        '{"path":"src/io.py","line":12}',
        True,
    ),
    Task("json", "只输出 JSON 数组，按字母顺序排列三个字符串：c、a、b。", '["a","b","c"]', True),
    Task(
        "json", 'Return only JSON with one key "ok" and boolean value false.', '{"ok":false}', True
    ),
    Task(
        "json", '只输出 JSON 对象，把并发数 2 记为整数键值，键名用 "batch"。', '{"batch":2}', True
    ),
    Task(
        "json",
        "Output only an array of the two file extensions, without dots: main.cpp test.py",
        '["cpp","py"]',
        True,
    ),
]


def unseen(tokenizer, run, batch, output, *, queued=False):
    """Two warm-ups, then 16 new questions in fixed bursts or one queue with EOS."""
    from statistics import median

    from benchmarks.common import token_digest
    from kazebox.cli import encode
    from kazebox.snapshot import QWEN4

    if batch < 1 or 16 % batch:
        raise ValueError("Use a batch that divides the 16 held-out questions")
    rows = [encode(tokenizer, t.prompt, model_id=QWEN4) for t in TASKS]
    for i in range(2):
        run([rows[i]], i)
    generated, measurements = [], []
    burst = len(rows) - 2 if queued else batch
    for start in range(2, len(rows), burst):
        metrics, ids = run(rows[start : start + burst], start)
        if len(ids) != burst or any(not 1 <= len(row) <= output for row in ids):
            raise ValueError("Expected a complete held-out burst")
        if not queued and any(len(row) != output for row in ids):
            raise ValueError("Fixed workload stopped early")
        generated.extend(ids)
        measurements.append(metrics)
    answers, visible = [], []
    eos = 0
    for task, ids in zip(TASKS[2:], generated, strict=True):
        end = next((i for i, tok in enumerate(ids) if tok in (248044, 248046)), len(ids))
        eos += end < len(ids)
        if queued and ((len(ids) < output and end == len(ids)) or end < len(ids) - 1):
            raise ValueError("Chat must stop on its first EOS or at the output limit")
        visible.append(ids[:end])
        answers.append(task.assess(tokenizer.decode(ids[:end])))
    tokens = sum(map(len, generated))
    elapsed = sum((tokens if queued else batch * output) / m["total_tps"] for m in measurements)
    decode = [m["decode_per_request"] for m in measurements if m["decode_per_request"] is not None]
    return {
        "workload": "queued" if queued else "unseen",
        "batch": batch,
        "output": output,
        "questions": len(answers),
        "input_hash": token_digest(rows[2:]),
        "output_hash": token_digest(generated),
        "before_eos_hash": token_digest(visible),
        "input_tokens": sum(map(len, rows[2:])),
        "match": sum(t["match"] for t in answers),
        "eos": eos,
        "failures": [i for i, t in enumerate(answers) if not t["match"]],
        "generated_tokens": tokens,
        "elapsed_s": round(elapsed, 3),
        "total_tps": round(tokens / elapsed, 3),
        **({"median_finish_ms": round(measurements[0]["median_finish_ms"], 3)} if queued else {}),
        "median_burst_ttft_ms": round(median(m["ttft_ms"] for m in measurements), 3),
        "last_ttft_ms": round(max(m["last_ttft_ms"] for m in measurements), 3),
        "decode_per_request": round(median(decode), 3) if decode else None,
        **{
            key: round(sum(m[key] for m in measurements), 1)
            for key in ("expert_file_mib", "expert_upload_mib", "expert_demote_mib")
            if key in measurements[0]
        },
    }
