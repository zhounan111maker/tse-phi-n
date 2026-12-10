# -*- coding: utf-8 -*-
"""
TSE 账本哈希链验证器
================================================================
逐条重放 tse_ledger.jsonl：
  1. 校验 prev 指针是否指向上一条记录的哈希（链结构）
  2. 重算本条内容哈希（内容完整性）
任何一处篡改 → 从该条起链全部断裂，立刻报出断点位置。

运行：python3 tse_verify.py [ledger_path]
================================================================
"""

import hashlib
import json
import sys


def verify(path):
    prev = "GENESIS"
    n = 0
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            h = rec.pop("hash")
            if rec.get("prev") != prev:
                return False, n, f"line {i}: prev-hash broken (tick={rec.get('tick')})"
            body = json.dumps(rec, ensure_ascii=False, sort_keys=True)
            if hashlib.sha256(body.encode()).hexdigest()[:16] != h:
                return False, n, (f"line {i}: content hash mismatch "
                                  f"(tick={rec.get('tick')}, event={rec.get('event')})")
            prev = h
            n += 1
    return True, n, f"chain intact, {n} records verified"


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "tse_ledger.jsonl"
    ok, n, msg = verify(path)
    print(("PASS  " if ok else "FAIL  ") + msg)
    sys.exit(0 if ok else 1)
