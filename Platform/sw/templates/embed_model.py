"""Emit a read-only assembly object containing the model and its byte count."""
import json
from pathlib import Path
import sys

model = Path(sys.argv[1]).resolve(strict=True)
print(f'''    .section .rodata.g_model,"a",@progbits
    .balign 16
    .globl g_model
    .type g_model,@object
g_model:
    .incbin {json.dumps(str(model), ensure_ascii=False)}
    .size g_model, .-g_model

    .section .rodata.g_model_len,"a",@progbits
    .balign 4
    .globl g_model_len
    .type g_model_len,@object
g_model_len:
    .word {model.stat().st_size}
    .size g_model_len, .-g_model_len''')
