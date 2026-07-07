# workspace 目录 — Python Docstring 规范

本规范适用于 `workspace/` 下所有 `.py` 文件。所有公共函数、类、方法 **必须** 包含符合以下格式的 docstring。

---

## 1. 总体格式（Google 风格）

三段式结构：**摘要** → **参数/返回值** → **示例**

```python
def func(arg1: type1, arg2: type2) -> ReturnType:
    """一句话概述函数功能。

    详细说明（可选），可多段。解释副作用、使用场景、注意事项。

    Args:
        arg1: 参数说明。多行时缩进对齐。
        arg2: 参数说明。多行时缩进对齐。

    Returns:
        返回值说明。

    Example:
        >>> func(x, y)
        expected_output
    """
```

---

## 2. 函数 docstring

### 要求

| 段落 | 必须 | 说明 |
|------|:---:|------|
| 摘要（首行） | ✅ | 一句话描述，以句号结尾 |
| 详细说明 | ⬜ | 跨行时摘要后空一行再写 |
| `Args:` | ✅ | 有参数时必须；无参数可省略 |
| `Returns:` | ✅ | 无返回值写 `None — …` |
| `Example:` | ✅ | 至少一个可运行的 doctest |

### 示例

```python
def debug_print(name: str, tensor: torch.Tensor) -> None:
    """Print tensor debugging info: shape, dtype, device, min, max, mean, has_nan.

    Args:
        name: Human-readable label for the tensor.
        tensor: The tensor to inspect.

    Returns:
        None — output is printed to stdout.

    Example:
        >>> t = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        >>> debug_print("t", t)
        t: shape=torch.Size([2, 2]), dtype=torch.float32, device=cpu, min=1.0000, max=4.0000, mean=2.5000, has_nan=False
    """
```

---

## 3. 类 docstring

### 要求

| 段落 | 必须 | 说明 |
|------|:---:|------|
| 摘要 | ✅ | 说明类的职责 |
| `Usage::` | ⬜ | 上下文管理器等推荐给出用法 |
| `Args:` | ✅ | `__init__` 的参数 |

### 示例

```python
class Timer:
    """Context manager for measuring elapsed wall-clock time.

    Usage::

        with Timer("forward") as t:
            output = model(x)
        # prints: [forward] 0.1234s

    Args:
        name: Label printed alongside the elapsed time.
    """
```

---

## 4. 方法 docstring

类的每个方法（包括 `__init__`、`__enter__`、`__exit__` 等魔术方法）都必须有 docstring。

```python
def __init__(self, name: str = "") -> None:
    """Initialize the timer.

    Args:
        name: Label for the timing output.
    """
    self.name = name

def __enter__(self) -> "Timer":
    """Start the timer and return self.

    Returns:
        The Timer instance (self).
    """
```

---

## 5. 排版规则

| 规则 | 正确 | 错误 |
|------|------|------|
| 三引号单独成行 | `"""..."""` 首尾独立 | `"""..."""` 紧贴文字 |
| 段落间空一行 | `Args:` 前空一行 | 段落粘连 |
| 类型在签名中 | `def f(x: int) -> str:` | 在 docstring 里重复写类型 |
| 模块/类引用 | 用双反引号 \`\`nn.Module\`\` | 裸写类名 |
| 缩进 | 多行参数续行缩进 4 空格 | 不缩进 |
| 摘要首行 | 以句号 `.` 结尾 | 无句号 |

### 正确 vs 错误示例

```python
# ❌ 错误：缺少 Args/Returns、Example
def foo(x, y):
    """计算和"""
    return x + y

# ✅ 正确
def add(a: int, b: int) -> int:
    """Return the sum of two integers.

    Args:
        a: First operand.
        b: Second operand.

    Returns:
        The sum of a and b.

    Example:
        >>> add(1, 2)
        3
    """
    return a + b
```

---

## 6. Doctest 要求

- `Example:` 段落中的代码 **必须** 是可执行的 doctest
- 验证命令：`uv run python -m doctest -v <file>.py`
- doctest 放在 docstring 最末尾，与 `Returns:` 之间空一行
- 多行输出需逐行精确匹配

---

## 7. 完整模版

```python
def function_name(arg1: Type1, arg2: Type2) -> ReturnType:
    """One-line summary ending with a period.

    Detailed description spanning multiple lines.  Explain edge cases,
    side effects, and when to use this function.

    Args:
        arg1: Description of arg1.  Wrap long lines with 4-space hanging indent
            for continuation.
        arg2: Description of arg2.

    Returns:
        Description of the return value.  Write ``None — …`` for functions
        that return None (typically I/O or side-effect functions).

    Example:
        >>> function_name(val1, val2)
        expected_result
    """
    # implementation
```
