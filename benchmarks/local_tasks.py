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
