"""deeplexity kernel — 可检查的检索内核.

三层数据模型：
    Candidate  检索层输出，raw 原样保留
    Evidence   取数层输出，sha256 内容寻址
    Answer     生成层输出，每条 claim 必须挂得上 evidence

判据：任何一条输出，都能倒着走到原始网页的某个字节。
"""

__version__ = "0.1.0"
